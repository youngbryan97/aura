"""Discourse follows the phase's reading within one scoped conversation."""
from __future__ import annotations

import pytest

from core.brain.discourse_tracker import DiscourseTracker
from core.conversation.session_scope import conversation_session_scope, conversation_turn_var
from core.state.aura_state import AuraState


@pytest.mark.asyncio
async def test_discourse_depth_counts_distinct_turns_and_resets_on_observed_change():
    tracker = DiscourseTracker()
    state = AuraState()

    async def observe(turn: str, topic: str) -> int:
        token = conversation_turn_var.set(turn)
        try:
            await tracker.update(state, topic=topic, partner="reader", origin="user")
            return state.cognition.discourse_depth
        finally:
            conversation_turn_var.reset(token)

    with conversation_session_scope("first"):
        assert await observe("one", "optics") == 1
        assert await observe("one", "optics") == 1
        assert await observe("two", "optics") == 2
        assert await observe("three", "general") == 0
        assert await observe("four", "instrumentation") == 1
        assert await observe("five", "instrumentation") == 2
    with conversation_session_scope("second"):
        assert await observe("six", "instrumentation") == 1
    assert tracker.get_status() == {"turn_count": 6, "last_topic": "instrumentation"}
