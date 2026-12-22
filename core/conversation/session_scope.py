"""Request-local conversation identity shared by chat, memory, and speech."""

from __future__ import annotations

import contextvars
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Final

MAX_CONVERSATION_ID_CHARS: Final = 128
MAX_CONVERSATION_TURN_ID_CHARS: Final = 128

conversation_session_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "aura_conversation_session",
    default="",
)
conversation_turn_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "aura_conversation_turn",
    default="",
)

#: What the person actually asked on this turn.
#:
#: LIVE DEFECT, 2026-08-19. "what is 7919 * 6367?" was answered with "the live
#: answer lane could not finish preparing". The runtime can compute that
#: exactly, and did not, because the code choosing the failure message had no
#: idea what had been asked — every degraded path returns a sentence about the
#: LANE rather than about the question. A fact the machine holds must not be
#: suppressed by a lane that was not ready to say it.
#:
#: Turn-scoped like the ids above, so a background tick cannot see a
#: foreground question or answer with one.
user_question_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "aura_user_question",
    default="",
)

MAX_USER_QUESTION_CHARS: Final = 4000

#: Whether this turn is hers: a remark while she watches, a thought she raises herself. Nobody said anything to her on
#: it, so what a reply would answer is not there to be answered.
#:
#: LIVE DEFECT, 7 November 2026, dress rehearsal. A remark's turn reads what she saw and heard. Allen Pan's video said
#: "test firing" and put "WHY?" on screen, and a stock answer keyed on a person's words ("headless", "test", "why")
#: was served as her remark: "Most likely, the headless test is exercising the generator in isolation ...". The same
#: night a docstring of her own source was said as a remark at a concert. Floors written to answer a person stand
#: down on a turn of hers (core/synthesis.py, core/conversation/response_reliability.py).
her_own_turn_var: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "aura_her_own_turn",
    default=False,
)


def is_her_own_turn() -> bool:
    """True inside a turn of hers (``her_own_turn_scope``)."""
    return bool(her_own_turn_var.get())


@contextmanager
def her_own_turn_scope(hers: bool = True) -> Iterator[bool]:
    """Mark the turn run inside as hers, or not, for its duration."""
    token = her_own_turn_var.set(bool(hers))
    try:
        yield bool(hers)
    finally:
        her_own_turn_var.reset(token)

#: Evidence actually handed to the model this turn.
#:
#: A MUTABLE set, replaced once per turn, because a ContextVar set inside a
#: child task does not propagate back to the parent — asyncio gives children a
#: COPY of the context. Readings are taken in child tasks and checked in the
#: parent, so the container is shared and the children mutate it.
_TURN_EVIDENCE: contextvars.ContextVar[set[str]] = contextvars.ContextVar(
    "aura_turn_evidence", default=frozenset()
)

LOCAL_CONVERSATION_ID: Final = "local"
# Native windows are an owner surface, not anonymous internal cognition.  The
# HTTP desktop and voice routes already derive this principal key for the same
# machine, so non-HTTP owner surfaces must join it rather than minting a third
# local conversation.
LOCAL_OWNER_CONVERSATION_ID: Final = "127.0.0.1"


def normalize_conversation_id(value: object) -> str:
    normalized = " ".join(str(value or "").strip().split())
    if any(ord(character) < 32 for character in normalized):
        return ""
    return normalized[:MAX_CONVERSATION_ID_CHARS]


def current_conversation_session(default: str = "") -> str:
    return normalize_conversation_id(conversation_session_var.get()) or normalize_conversation_id(
        default
    )



def conversation_message_identity() -> dict[str, str]:
    """The admitted identity that may be attached to a retained message."""
    from core.conversation.our_shared_past import current_shared_past_scope

    scope = current_shared_past_scope()
    session_id = current_conversation_session(scope.session_id if scope is not None else "")
    identity = {"session_id": session_id}
    if scope is not None:
        identity.update(principal_id=scope.principal_id, principal_surface=scope.principal_surface)
    return identity


def entries_in_current_conversation(entries: Iterable[dict]) -> list[dict]:
    """Project a mixed history into the exact identity bound by the caller."""
    identity = conversation_message_identity()
    return [
        entry for entry in entries
        if isinstance(entry, dict) and (
            not identity["session_id"]
            or all(entry.get(key) == value for key, value in identity.items())
        )
    ]


def stamp_working_evidence(message: dict) -> dict:
    """Bind a runtime reading that is retained in shared working memory."""
    from core.utils.injected_blocks import stamp_grounding

    message.update(conversation_message_identity())
    message["turn_id"] = current_conversation_turn()
    return stamp_grounding(message)


def normalize_conversation_turn_id(value: object) -> str:
    normalized = " ".join(str(value or "").strip().split())
    if any(ord(character) < 32 for character in normalized):
        return ""
    return normalized[:MAX_CONVERSATION_TURN_ID_CHARS]


def current_conversation_turn(default: str = "") -> str:
    return normalize_conversation_turn_id(
        conversation_turn_var.get()
    ) or normalize_conversation_turn_id(default)


@contextmanager
def conversation_session_scope(session_id: str) -> Iterator[str]:
    normalized = normalize_conversation_id(session_id)
    if not normalized:
        raise ValueError("conversation session identity is required")
    token = conversation_session_var.set(normalized)
    try:
        yield normalized
    finally:
        conversation_session_var.reset(token)


__all__ = [
    "LOCAL_CONVERSATION_ID",
    "LOCAL_OWNER_CONVERSATION_ID",
    "MAX_CONVERSATION_ID_CHARS",
    "MAX_CONVERSATION_TURN_ID_CHARS",
    "conversation_session_scope",
    "conversation_session_var",
    "conversation_turn_var",
    "current_conversation_session",
    "current_conversation_turn",
    "normalize_conversation_id",
    "normalize_conversation_turn_id",
    "record_solved_answer",
    "the_persons_own_words",
    "solved_answers",
]


def set_user_question(text: object) -> None:
    """Record what this turn was asked, for anything that needs to answer it."""
    body = " ".join(str(text or "").split())[:MAX_USER_QUESTION_CHARS]
    user_question_var.set(body)
    # A fresh container per turn, so evidence from the previous one cannot be
    # mistaken for evidence in hand now.
    _TURN_EVIDENCE.set(set())
    _STANDALONE_SOLVED.set({})


# Some standalone skill callers set a question without a chat delivery
# boundary. Their answers are still held only in that local context tree.
_STANDALONE_SOLVED: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "aura_standalone_solved_answers", default=None,
)


def reset_for_test() -> None:
    """Clear the standalone answer scope in the calling context."""
    _STANDALONE_SOLVED.set(None)


def record_solved_answer(name: object, answer: object) -> None:
    """Keep an answer in the exact turn that computed it."""
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody

    label = str(name or "").strip()
    body = str(answer or "").strip()
    if not label or not body:
        return
    custody = current_turn_evidence_custody()
    if custody is not None:
        custody.record_solved_answer(label, body)
    elif not current_conversation_turn():
        holder = _STANDALONE_SOLVED.get()
        if holder is not None:
            holder[label] = body


def solved_answers() -> dict[str, str]:
    """Everything worked out exactly in this turn, newest last."""
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody

    custody = current_turn_evidence_custody()
    if custody is not None:
        return custody.solved_answers()
    if current_conversation_turn():
        return {}
    return dict(_STANDALONE_SOLVED.get() or {})


def record_evidence_delivered(name: object) -> None:
    """Note that a reading was actually handed to the model this turn."""
    label = str(name or "").strip()
    if not label:
        return
    holder = _TURN_EVIDENCE.get()
    if isinstance(holder, set):
        holder.add(label)


def evidence_delivered() -> frozenset[str]:
    """What the model was given this turn, as far as anything recorded it."""
    return frozenset(_TURN_EVIDENCE.get() or ())


def current_user_question() -> str:
    """What this turn was asked, or empty outside a turn."""
    return str(user_question_var.get() or "")


def the_request_in(context: object) -> str:
    """The request a capability was called for, from its call's context: each different wording once.

    The objective and the message of one call are usually the same words, and
    joined they were the request twice over (LIVE 2026-10-05, a build's record
    of what was asked).
    """
    said: list[str] = []
    held = context if isinstance(context, dict) else {}
    for key in ("objective", "message", "user_message", "goal"):
        text = " ".join(str(held.get(key) or "").split())
        if text and not any(text in other for other in said):
            said = [other for other in said if other not in text] + [text]
    return " ".join(said)


def the_persons_own_words(fallback: object = "") -> str:
    """What the person asked, preferring their words over anything restated.

    A skill's arguments are filled in by the model, so a requirement read from
    them is read from a paraphrase. LIVE, 2026-08-22: asked for six slides,
    the document builder received request="present system funders" and the
    count reader found nothing, so the requirement went unchecked and a
    three-section deck was reported as finished.

    Any capability that reads a REQUIREMENT — how many, what shape, what must
    be covered — should read it here. Values the model chose, like which path
    to run or which URL to fetch, are properly its own and belong in the
    arguments.
    """
    asked = current_user_question().strip()
    return asked or str(fallback or "").strip()
