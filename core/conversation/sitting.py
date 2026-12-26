"""Where a sitting begins: the run of a conversation since the last break long enough to end one.

One definition for every part of her that asks what "now" covers: what they have watched this sitting
(core/skills/watching_together.py) and which earlier exchanges a request is read with
(core/conversation/history_reach.py).

LIVE 7 November 2026, after a day of rehearsals: her store held seven earlier exchanges asking "So what did you think
of all three?", each from a sitting of its own and each answered of three other videos. Asked it again, the request
bore on all seven by meaning, and the earlier answers came with it.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from threading import Lock
from typing import Any

__all__ = [
    "A_SITTING_BREAKS_AFTER_S", "DeskConversation", "bind_desk_conversation",
    "current_desk_conversation", "desk_context", "record_desk_conversation", "sitting_begins", "when",
]

#: A quiet this long ends a sitting: the inactivity timeout that has divided sessions of use since Catledge and Pitkow
#: (1995) put it at 25.5 minutes, rounded up as it is everywhere it is used. On 7 November 2026 the rehearsals were 41
#: to 47 minutes apart, and within one, her remarks and the person's requests left no quiet over five minutes.
A_SITTING_BREAKS_AFTER_S = 30 * 60.0


@dataclass(frozen=True, slots=True)
class DeskConversation:
    session_id: str
    principal: str
    exchange_id: str
    delivered_at: float
    work_subject_id: str = ""
    user_message: str = field(default="", repr=False)
    admitted_at: float | None = None

    def __post_init__(self) -> None:
        if not (self.session_id and self.principal and self.exchange_id
                and math.isfinite(self.delivered_at) and self.delivered_at > 0):
            raise ValueError("a desk conversation needs a delivered exchange in an authenticated session")
        if self.admitted_at is not None and (not math.isfinite(self.admitted_at) or self.admitted_at <= 0):
            raise ValueError("a desk conversation needs a valid admission time")

    @property
    def turn_order(self) -> tuple[float, float]:
        """Keep the last user turn when an older request takes longer to finish."""
        return self.admitted_at or self.delivered_at, self.delivered_at

    def inquiry_delivery_key(self, question: str) -> str:
        """Identify the delivered exchange to which an inquiry could return."""
        question = question.strip()
        if not question or self.work_subject_id or question != self.user_message.strip():
            return ""
        identity = ("inquiry-delivery.v1", self.session_id, self.principal,
                    self.exchange_id, self.delivered_at, question)
        return hashlib.sha256(json.dumps(identity).encode("ascii")).hexdigest()


@dataclass(frozen=True, slots=True)
class DeskContext:
    conversation: DeskConversation | None


_DESK_LOCK = Lock()
_LAST_DESK_CONVERSATION: DeskConversation | None = None
_DESK_CONTEXT: ContextVar[DeskContext | None] = ContextVar("aura_desk_conversation", default=None)


def record_desk_conversation(conversation: DeskConversation) -> None:
    """Carry forward the owner conversation that the desktop just received."""
    global _LAST_DESK_CONVERSATION
    with _DESK_LOCK:
        current = _LAST_DESK_CONVERSATION
        if current is None or conversation.turn_order > current.turn_order:
            _LAST_DESK_CONVERSATION = conversation


def current_desk_conversation() -> DeskConversation | None:
    with _DESK_LOCK:
        conversation = _LAST_DESK_CONVERSATION
    if conversation is None or time.time() - conversation.delivered_at > A_SITTING_BREAKS_AFTER_S:
        return None
    return conversation


def desk_context() -> DeskContext | None:
    return _DESK_CONTEXT.get()


@contextmanager
def bind_desk_conversation(conversation: DeskConversation | None) -> Iterator[None]:
    token = _DESK_CONTEXT.set(DeskContext(conversation))
    try:
        yield
    finally:
        _DESK_CONTEXT.reset(token)


def when(value: Any) -> float | None:
    """Seconds since the epoch, from an epoch number or an ISO 8601 time; None when it says neither."""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError, OSError):
        pass  # not a failure: not a number, so it is read as an ISO time next
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError, OverflowError, OSError):
        return None  # not a failure: neither a number nor an ISO time is no time


def sitting_begins(times: Sequence[float | None], now: float) -> int:
    """The index of the first of ``times`` (oldest first) in the sitting that is still going at ``now``.

    ``len(times)`` when the last is a sitting ago; 0 when any time is unknown, since a break that cannot be measured
    divides nothing.
    """
    if any(at is None for at in times):
        return 0
    later = float(now)
    for index in range(len(times) - 1, -1, -1):
        at = float(times[index])  # type: ignore[arg-type]
        if later - at > A_SITTING_BREAKS_AFTER_S:
            return index + 1
        later = at
    return 0
