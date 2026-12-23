"""A fragment that looks like an action is not sufficient to perform it."""
from unittest.mock import AsyncMock

import pytest

from interface.routes import chat_carrying_out, chat_desktop_objective_gates, chat_registered_binding


@pytest.mark.asyncio
@pytest.mark.parametrize("statement", [
    "> Open the door", "“Open the door”", "Mira wrote: Open the door.",
    "Open the door. Just kidding.", "What if I said: open the door?",
    "Just spitballing here: open the door.", "Can we talk about opening the door?",
    "Suppose I asked you to open the door.", "Open the door — jk",
])
async def test_even_a_confident_effect_proposal_cannot_execute_withheld_words(monkeypatch, statement):
    def unexpected(*args, **kwargs):
        pytest.fail("A mention reached the action dispatcher")

    monkeypatch.setattr(chat_registered_binding, "_active_owner", lambda _: True)
    monkeypatch.setattr(chat_registered_binding, "_read", unexpected)
    assert await chat_registered_binding.run_registered_binding(statement) is None
    monkeypatch.setattr(chat_carrying_out, "_his", lambda _: False)
    monkeypatch.setattr(chat_carrying_out, "this_turn", unexpected)
    assert not await chat_carrying_out.take_up_what_is_asked(statement, session_id="one", typed=statement)
    state = {"attempted": False}
    run = chat_desktop_objective_gates._lifted_run_desktop_objective_tracked
    monkeypatch.setattr(chat_desktop_objective_gates, "let_go_of", unexpected)
    assert await run(statement, cognitive_reply="", _desktop_exec_state=state, conversation_only_surface=False,
                     pending_exchange_id=None) is None
    assert not state["attempted"]
    handoff = AsyncMock(side_effect=unexpected)
    result = await chat_desktop_objective_gates._lifted_apply_desktop_objective_chokepoint(
        "A discussion.", "talk", _desktop_exec_state=state, _semantic_user_message=statement,
        conversation_only_surface=False, is_benchmark=False, _run_desktop_objective_tracked=handoff,
    )
    assert result == ("A discussion.", "talk")
    handoff.assert_not_awaited()
