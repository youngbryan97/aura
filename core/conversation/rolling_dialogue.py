"""The tail of authenticated dialogue available to social observers this turn."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any

from core.conversation.delivered_history import dialogue_binding
from core.conversation.sitting import A_SITTING_BREAKS_AFTER_S
from core.conversation.transcript_scope import recorded_time, same_transcript
from core.utils.injected_blocks import is_stamped_runtime_payload

# The topic engine expires an anchor after eight messages.
MAX_PAIRS = 4


@dataclass(frozen=True, slots=True)
class DialogueWindow:
    identity: tuple[str, str, str]
    # Keep speaker and time separate. A later remark by Aura cannot be
    # joined to the person's next words or to the answer's delivery hash.
    messages: tuple[tuple[str, str, float], ...] = field(repr=False)
    nonclosing_replies: frozenset[int] = frozenset()
    partial_answers: frozenset[int] = frozenset()
    token: object = field(default_factory=object, repr=False, compare=False)
    # The delivery id identifies the authenticated exchange, including its user text.
    user_turn_ids: tuple[str, ...] = ()

    def history(self) -> list[dict]:
        session, person, surface = self.identity
        return [
            dict(role=role, content=words, timestamp=at, session_id=session,
                 principal_id=person, principal_surface=surface)
            for role, words, at in self.messages
        ]


def admitted_dialogue(exchanges: Any, session: str, turn: str) -> DialogueWindow | None:
    """Freeze a contiguous suffix at the scoped transcript read, before generation."""
    from core.conversation.our_shared_past import current_shared_past_scope

    scope = current_shared_past_scope()
    if (scope is None or session != scope.session_id or not scope.principal_id or not scope.principal_surface
            or not isinstance(exchanges, (list, tuple))):
        return None
    identity = session, scope.principal_id, scope.principal_surface
    later = recorded_time(scope.admitted_at)
    if later is None or not 0 < later < 253402300800:  # UTC year 10000
        return DialogueWindow(identity, ())
    occurrences: set[str] = set()
    seen = {scope.exchange_id}
    turns = {turn}
    groups = []
    total = 0
    for item in reversed(exchanges[-MAX_PAIRS:]):
        if not is_stamped_runtime_payload(item):
            break
        origin = item.get("session_id")
        if not isinstance(origin, str) or not same_transcript(origin, session, desktop_host=scope.desktop_host):
            break
        if item.get("principal_id", identity[1]) != identity[1] or item.get("principal_surface", identity[2]) != identity[2]:
            break
        user, answer = item.get("user"), item.get("aura")
        exchange_id, delivered = item.get("exchange_id"), item.get("delivery_turn_id")
        if not all(isinstance(x, str) and x.strip() for x in (user, answer, exchange_id, delivered)):
            break
        incomplete = item.get("answer_incomplete") is True
        if (exchange_id in seen or delivered in turns or item.get("status", "complete") != "complete"
                or answer.strip() == "..." or len(user) > 4096 or len(answer) > 32_768
                or sha256(answer.encode(errors="replace")).hexdigest() != item.get("delivered_response_sha256")
                or item.get("dialogue_binding") != dialogue_binding(
                    origin, *identity[1:], user, delivered, item["delivered_response_sha256"], incomplete=incomplete)):
            break
        opened, closed = recorded_time(item.get("opened_at")), recorded_time(item.get("timestamp"))
        if opened is None or closed is None or not 0 < opened <= closed <= later:
            break
        group = [("user", user, opened), ("assistant", answer, closed)]
        remarks = item.get("identified_dialogue", ())
        included = item.get("said_after", ())
        if (not isinstance(remarks, (list, tuple)) or not isinstance(included, (list, tuple))
                or len(remarks) != len(included) or len(remarks) > 2 * MAX_PAIRS - 2):
            break
        # Validate the entire group in order. Dropping a bad final remark
        # would make a different remark appear to be the one answered.
        for remark, text in zip(remarks, included, strict=True):
            if not isinstance(remark, (list, tuple)) or len(remark) != 3:
                break
            identifier, stamp, words = remark
            at = recorded_time(stamp)
            if (not isinstance(identifier, str) or not identifier.strip() or identifier in occurrences
                    or not isinstance(words, str) or not words.strip() or words != text or len(words) > 4096
                    or at is None or not group[-1][2] <= at <= later or at - group[-1][2] > A_SITTING_BREAKS_AFTER_S):
                break
            occurrences.add(identifier)
            group.append(("assistant", words, at))
        if len(group) != 2 + len(remarks):
            break
        if later - group[-1][2] > A_SITTING_BREAKS_AFTER_S or total + len(group) > 2 * MAX_PAIRS:
            break
        seen.add(exchange_id)
        turns.add(delivered)
        groups.append((group, incomplete, "" if item.get("attached_source_ids") else delivered))
        total += len(group)
        later = opened
    messages = []
    user_turn_ids = []
    nonclosing = set()
    partial = set()
    for group, incomplete, delivered in reversed(groups):
        start = len(messages)
        nonclosing.update(range(start + 2, start + len(group)))
        if incomplete:
            partial.add(start + 1)
        messages.extend(group)
        user_turn_ids.extend((delivered, *("" for _ in group[1:])))
    return DialogueWindow(identity, tuple(messages), frozenset(nonclosing | partial), frozenset(partial),
                          user_turn_ids=tuple(user_turn_ids))


def current_dialogue() -> DialogueWindow | None:
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody

    custody = current_turn_evidence_custody()
    if custody is None or not custody.admits_current_execution():
        return None
    return custody.dialogue()


def separate_last_remarks(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Restore speaker boundaries only inside a complete pair already retained.

    The model sees each later remark as its own turn. No material omitted
    for policy, relevance, repair or budget can be put back by this step.
    """
    if len(messages) < 2 or messages[-2]["role"] != "user" or messages[-1]["role"] != "assistant":
        return messages
    window = current_dialogue()
    if window is None:
        return messages
    start = next((i for i in reversed(range(len(window.messages))) if window.messages[i][0] == "user"), -1)
    if start < 0 or window.messages[start][1] != messages[-2]["content"]:
        return messages
    replies = window.messages[start + 1:]
    if len(replies) < 2 or "\n\n".join(words for _, words, _ in replies) != messages[-1]["content"]:
        return messages
    from datetime import UTC, datetime

    return [*messages[:-1], *(
        {"role": "assistant", "content": words, "completed_utc": datetime.fromtimestamp(at, UTC).isoformat(timespec="minutes")}
        for _, words, at in replies
    )]
