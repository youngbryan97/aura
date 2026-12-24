"""Translate authenticated, completed exchanges into model dialogue history."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from typing import Any

from core.conversation.history_reach import HistoryReach, measure_reach
from core.conversation.sitting import when
from core.utils.injected_blocks import is_stamped_runtime_payload

VISIBLE_CONVERSATION_EXCHANGES = 40


def dialogue_binding(
    session: str, principal: str, surface: str, user: str, turn: str, digest: str, *, incomplete: bool = False,
) -> str:
    """Detect mix-ups after the loader checks access, without exposing the principal in model context."""
    return sha256(json.dumps([session, principal, surface, user, turn, digest, incomplete]).encode()).hexdigest()


def delivered_history_metadata(
    metadata: object, *, original_answer: bool, reader: tuple[str, str, str, str],
) -> dict[str, Any]:
    """Project the same evidence from an in-memory or durably stored exchange."""
    metadata = metadata if isinstance(metadata, dict) else {}
    action = metadata.get("action_episode")
    provenance = metadata.get("answer_provenance")
    work = metadata.get("work_subject_id")
    inquiry = metadata.get("inquiry_binding")
    refs = metadata.get("attached_source_ids")
    result = {
        "action_episode": dict(action) if isinstance(action, dict) else None,
        "answer_provenance": dict(provenance) if original_answer and isinstance(provenance, dict) else None,
        **({"work_subject_id": work} if isinstance(work, str) and work else {}),
        **({"inquiry_binding": inquiry} if isinstance(inquiry, dict) else {}),
    }
    if refs:
        from core.conversation.attachments import attachment_ids

        if checked_refs := attachment_ids(refs):
            result["attached_source_ids"] = checked_refs
    turn = metadata.get("delivery_turn_id")
    digest = metadata.get("delivered_response_sha256")
    if original_answer and isinstance(turn, str) and turn and isinstance(digest, str) and len(digest) == 64:
        result.update(delivery_turn_id=turn, delivered_response_sha256=digest)
        problem = metadata.get("measurement_problem_sha256")
        if isinstance(problem, str) and len(problem) == 64:
            result["measurement_problem_sha256"] = problem
        incomplete = metadata.get("answer_incomplete") is True
        if incomplete:
            result["answer_incomplete"] = True
        if all(reader):
            result["dialogue_binding"] = dialogue_binding(*reader, turn, digest, incomplete=incomplete)
    return result


@dataclass
class ReachedHistory:
    """The dialogue this turn reaches, and an honest note about the rest."""

    messages: list[dict[str, str]] = field(default_factory=list)
    note: str = ""
    reach: HistoryReach | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "messages": len(self.messages),
            "note": bool(self.note),
            "reach": self.reach.to_dict() if self.reach is not None else None,
        }


def _attested_pairs(
    exchanges: Any,
    *,
    max_pairs: int | None = None,
    on_unattested: Callable[[Any], None] | None = None,
) -> list[dict[str, Any]]:
    """Runtime-attested user/assistant pairs that were actually delivered."""

    if not isinstance(exchanges, Sequence) or isinstance(exchanges, (str, bytes)):
        return []
    pairs: list[dict[str, Any]] = []
    candidates = list(exchanges)
    if max_pairs is not None:
        candidates = candidates[-max(1, int(max_pairs)) :]
    for entry in candidates:
        if not isinstance(entry, dict):
            continue
        if not is_stamped_runtime_payload(entry):
            if on_unattested is not None:
                on_unattested(entry)
            continue
        # Preserve delivered evidence, including code and list structure. The
        # context assembler owns allocation against the model's input budget.
        user_text = str(entry.get("user") or "").strip()
        aura_text = str(entry.get("aura") or "").strip()
        if not user_text or not aura_text or aura_text == "...":
            continue
        remarks = _remarks(entry.get("said_after"))
        pair = {"user": user_text, "aura": "\n\n".join([aura_text, *remarks]),
                "reply": aura_text, "remarks": remarks}
        if isinstance(identity := entry.get("exchange_id"), str) and identity:
            pair["exchange_id"] = identity
        # When it was last active, for where a sitting begins (core/conversation/sitting.py): when it was completed, or
        # when she last said something after it.
        completed = when(entry.get("timestamp"))
        if completed is not None:
            try:
                pair["completed_utc"] = datetime.fromtimestamp(completed, UTC).isoformat(timespec="minutes")
            except (OverflowError, OSError, ValueError):
                pass
        known = [at for at in (completed, when(entry.get("last_said_at"))) if at]
        if known:
            pair["at"] = max(known)
        pairs.append(pair)
    return pairs


def _remarks(said_after: Any) -> list[str]:
    if not isinstance(said_after, Sequence) or isinstance(said_after, (str, bytes)):
        return []
    return [words.strip() for words in said_after if isinstance(words, str) and words.strip()]


#: Where remarks of hers are left out of an exchange to fit the sitting, this stands in their place.
LEFT_OUT = "[…]"


def _the_sitting_fitted(pairs: list[dict[str, Any]], now: float | None = None) -> list[dict[str, Any]]:
    """``pairs`` with the sitting going on now fitted to the room it is read whole in, by leaving out remarks of hers.

    LIVE 8 November 2026, the demo: asked "So what did you think of all three?", her conversation held the sitting's
    three watchings, each an exchange of the request, her answer and what she said while it played, 24,000 characters
    in all. The sitting was over the room it is read whole in (READ_AS_IT_GOES_CHARS), the request bore by meaning
    on none of it, and only the last exchange reached her: she said she had predicted "a moral panic" of a video she
    had predicted the opposite of, and thanked the video's makers for "admitting his prediction was wrong".

    What the person asked and her answers stay whole, and so does the last thing she said after each, her thoughts
    once it was over. Her remarks while it played go first, the earliest of the longest exchange each time, each run
    of them left out marked where it was.
    """
    from core.conversation.history_reach import (
        READ_AS_IT_GOES_CHARS,
        _exchange_chars,
        _this_sitting,
    )

    sitting = _this_sitting(pairs, now)
    if sitting is None:
        return pairs
    fitted = [dict(pair) for pair in pairs]
    left_out: dict[int, set[int]] = {index: set() for index in sitting}

    def written(index: int) -> str:
        pair = fitted[index]
        parts, gap = [pair["reply"]], False
        for number, remark in enumerate(pair["remarks"]):
            if number in left_out[index]:
                gap = True
                continue
            if gap:
                parts.append(LEFT_OUT)
                gap = False
            parts.append(remark)
        return "\n\n".join(parts)

    while sum(_exchange_chars(fitted[index]) for index in sitting) > READ_AS_IT_GOES_CHARS:
        open_to_it = [index for index in sitting
                      if "reply" in fitted[index] and len(left_out[index]) < len(fitted[index]["remarks"]) - 1]
        if not open_to_it:
            break
        index = max(open_to_it, key=lambda at: _exchange_chars(fitted[at]))
        left_out[index].add(min(set(range(len(fitted[index]["remarks"]) - 1)) - left_out[index]))
        fitted[index]["aura"] = written(index)
    return fitted


def _as_messages(
    pairs: Sequence[dict[str, str]], *, with_timing: bool = False,
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    for pair in pairs:
        messages.append({"role": "user", "content": pair["user"]})
        messages.append({
            "role": "assistant",
            "content": pair["aura"],
            **({"completed_utc": pair["completed_utc"]} if with_timing and pair.get("completed_utc") else {}),
        })
    return messages


def retained_exchange_timing(messages: Sequence[dict[str, str]]) -> str:
    """When the retained replies were delivered, in the order shown to the model."""
    replies = [message for message in messages if message.get("role") == "assistant"]
    dates = [message.get("completed_utc") for message in replies]
    if not any(dates):
        return ""
    return (
        "## RETAINED CONVERSATION TIMES\n"
        "Completion times of the recorded replies supplied with this turn, in transcript order: "
        + ", ".join(date or "unknown" for date in dates)
        + ". These are conversation records."
    )


def delivered_exchange_messages(
    exchanges: Any,
    *,
    max_pairs: int | None = None,
    on_unattested: Callable[[Any], None] | None = None,
) -> list[dict[str, str]]:
    """Return only runtime-attested user/assistant pairs already delivered."""

    return _as_messages(
        _attested_pairs(exchanges, max_pairs=max_pairs, on_unattested=on_unattested)
    )


def reached_exchange_messages(
    exchanges: Any,
    *,
    budget_chars: int = 0,
    request: str = "",
    max_pairs: int | None = None,
    on_unattested: Callable[[Any], None] | None = None,
) -> ReachedHistory:
    """The exchanges this turn can afford and bears on, rather than every exchange there is.

    Recency is not a budget. Admitting forty exchanges because forty
    exchanges exist put eighty-three seconds of prefill in front of a
    thirty-one character question, live on 2026-09-17. What is retained is
    the last exchange and the earlier ones the request bears on
    (core/conversation/history_reach.py).
    """

    pairs = _attested_pairs(
        exchanges, max_pairs=max_pairs, on_unattested=on_unattested
    )
    if not pairs:
        return ReachedHistory()

    if str(request or "").strip():
        # Only a turn that answers a request. Her own turns read the sitting whole as it is, and their prompts begin
        # the same way each time, so each reuses what the last one read (core/brain/llm/prompt_cache.py).
        pairs = _the_sitting_fitted(pairs)
    began = time.monotonic()
    reach = measure_reach(pairs, budget_chars=budget_chars, request=request)
    if str(request or "").strip():
        # Which earlier exchanges the request bears on is read by meaning: retrieval, on the turn's receipt. LIVE
        # 16 November 2026, 14:41 local, 3.25 s passed between her thinking's start and this choice, untimed.
        from core.verify.turn_receipt import record_latency

        record_latency("retrieval", time.monotonic() - began)
    if not reach.cuts_anything:
        return ReachedHistory(messages=_as_messages(pairs, with_timing=True), reach=reach)

    # How much of the conversation is here, as a reading: what to say about the rest is hers (F06; its sentence
    # telling her to "say you would need to look it up" went on 16 November 2026).
    note = (
        f"[CONVERSATION HELD: {len(pairs)} completed exchanges; {reach.retained} below; {reach.dropped} not here.]"
    )
    return ReachedHistory(
        messages=_as_messages([pairs[index] for index in reach.kept], with_timing=True),
        note=note,
        reach=reach,
    )


def reached_history_for_turn(
    context: Mapping[str, Any],
    *,
    budget_chars: int = 0,
    max_pairs: int | None = None,
    on_unattested: Callable[[Any], None] | None = None,
) -> ReachedHistory:
    """Use the same attested history policy across user-facing reply paths."""
    from core.conversation.rolling_dialogue import separate_last_remarks

    reached = reached_exchange_messages(
        context.get("recent_completed_exchanges"),
        budget_chars=budget_chars,
        request="" if context.get("her_own_turn") else str(context.get("visible_user_message") or ""),
        max_pairs=max_pairs,
        on_unattested=on_unattested,
    )
    reached.messages = separate_last_remarks(reached.messages)
    return reached


def messages_the_request_reaches(messages: Any, request: str) -> list[dict[str, str]]:
    """The exchanges of a user/assistant transcript that ``request`` reaches.

    The same reach as :func:`reached_exchange_messages`, for a caller that
    holds the turn's transcript as messages rather than exchanges.
    """

    held = [dict(message) for message in messages or () if isinstance(message, dict)]
    starts = [index for index, message in enumerate(held) if message.get("role") == "user"]
    if len(starts) < 2:
        return held
    exchanges = [
        {
            "user": str(held[start].get("content") or ""),
            "aura": "\n".join(
                str(message.get("content") or "")
                for message in held[start + 1 : end]
                if message.get("role") == "assistant"
            ),
        }
        for start, end in zip(starts, [*starts[1:], len(held)], strict=True)
    ]
    reach = measure_reach(exchanges, request=request)
    if not reach.cuts_anything:
        return held
    bounds = list(zip(starts, [*starts[1:], len(held)], strict=True))
    return [message for index in reach.kept for message in held[bounds[index][0] : bounds[index][1]]]


__all__ = [
    "VISIBLE_CONVERSATION_EXCHANGES",
    "ReachedHistory",
    "delivered_exchange_messages",
    "messages_the_request_reaches",
    "reached_exchange_messages",
    "reached_history_for_turn",
    "retained_exchange_timing",
]
