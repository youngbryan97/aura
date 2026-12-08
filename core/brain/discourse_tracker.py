"""Carry the depth of the topic already read by conversational dynamics."""
from __future__ import annotations

from core.conversation.session_scope import current_conversation_session, current_conversation_turn


class DiscourseTracker:
    """Count incoming turns on an observed topic within the same conversation.

    The dynamics phase owns the topic, callback anchors and conversation energy.
    An intensity or a topic transition cannot establish a person's emotional trend.
    """

    def __init__(self) -> None:
        self._turn_count = 0
        self._last_topic: str | None = None

    async def update(self, state, *, topic: str, partner: str, origin: str) -> None:
        cog = state.cognition
        # A session is the conversation's identity. A separate partner lookup
        # can become more specific as the phase records that same person.
        session = current_conversation_session()
        scope = [session] if session else [partner, origin]
        turn_id = current_conversation_turn()
        previous = cog.modifiers.get("discourse_topic_observation") or {}
        same_scope = previous.get("scope") == scope
        same_turn = same_scope and bool(turn_id) and previous.get("turn_id") == turn_id
        if same_turn:
            return

        self._turn_count += 1
        # The dynamics engine uses 'general' when no topic could be identified.
        observed = topic if topic and topic != "general" else ""
        same_topic = same_scope and previous.get("topic") == observed
        cog.discourse_depth = (cog.discourse_depth + 1 if same_topic else 1) if observed else 0
        cog.modifiers["discourse_topic_observation"] = {
            "scope": scope,
            "turn_id": turn_id,
            "topic": observed,
        }
        self._last_topic = observed or None

    def get_status(self) -> dict:
        return {"turn_count": self._turn_count, "last_topic": self._last_topic}
