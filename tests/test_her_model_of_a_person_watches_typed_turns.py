"""A turn typed into her chat reaches her model of the person who typed it.

Her chat answers typed turns without running a phase, and the conversational dynamics phase was the only thing that
told her model of a person what they did and asked. On 13 November 2026 it had learned nothing from anything Bryan
typed. The chat's durable post-reply step now hands each typed exchange over once (core/social/watching_people.py).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.conation import what_she_wants
from core.consciousness import theory_of_mind
from core.conversational import dynamics
from core.social import watching_people


@pytest.fixture
def watched(monkeypatch):
    seen: list[dict] = []
    monkeypatch.setattr(theory_of_mind, "watch_the_turn", lambda who, **k: seen.append({"who": who, **k}))
    monkeypatch.setattr(dynamics, "_engine_instance", None)
    monkeypatch.setattr(
        what_she_wants, "get_what_she_wants",
        lambda: SimpleNamespace(about=SimpleNamespace(read_already=lambda *_: None)),
    )
    return seen


def test_what_they_did_and_what_her_last_move_was_reach_her_model(watched):
    assert watching_people.watch_a_typed_exchange("bryan", "How do black holes form?", "From collapsing stars.")
    assert watching_people.watch_a_typed_exchange(
        "bryan", "Wait, why do they collapse?", "Gravity wins.",
        previous_reply="From collapsing stars.",
    )

    first, second = watched
    assert first["who"] == "bryan" and first["their_act"] == "question" and first["her_act"] == ""
    # The second question faced her first answer, and her model is told so.
    assert second["their_act"] == "question" and second["her_act"] == "reply"


def test_nobody_named_reaches_nothing(watched):
    assert watching_people.watch_a_typed_exchange("", "hello", "Hi.") is False
    assert watched == []


def test_the_chat_hands_each_typed_exchange_over_from_its_post_reply_step():
    """Read by the parse of the chat's durable post-reply step, not by its wording: the step hands the exchange, who
    typed it and what she said, and the reply before it where there was one."""
    import ast
    from pathlib import Path

    tree = ast.parse(Path("interface/routes/chat_preflight.py").read_text(encoding="utf-8"))
    step = next(node for node in ast.walk(tree)
                if isinstance(node, ast.AsyncFunctionDef) and node.name == "_run_chat_turn_memory_log_item")
    assert any(isinstance(call, ast.Await) and isinstance(call.value, ast.Call)
               and isinstance(call.value.func, ast.Name) and call.value.func.id == "_apply_chat_memory_log_item"
               for call in ast.walk(step))
    apply = next(node for node in ast.walk(tree)
                 if isinstance(node, ast.AsyncFunctionDef) and node.name == "_apply_chat_memory_log_item")
    handed = [call for call in ast.walk(apply) if isinstance(call, ast.Call)
              and any(isinstance(arg, ast.Name) and arg.id == "watch_a_typed_exchange" for arg in call.args)]
    assert len(handed) == 1, "the post-reply step hands each typed exchange over once"
    call = handed[0]
    given = [arg.id for arg in call.args if isinstance(arg, ast.Name)]
    assert given[given.index("watch_a_typed_exchange") + 1:] == ["user_id", "user_message", "aura_response"]
    earlier = next(k.value for k in call.keywords if k.arg == "previous_reply")
    # The reply before this one, and nothing where this is the first exchange of the window.
    assert isinstance(earlier, ast.IfExp)
    assert isinstance(earlier.body, ast.Attribute) and earlier.body.attr == "reply"
    assert isinstance(earlier.body.value, ast.Subscript) and ast.literal_eval(earlier.body.value.slice) == -2
    assert ast.literal_eval(earlier.orelse) == ""


def test_a_new_session_does_not_inherit_previous_reply_or_change_the_live_dynamics(watched):
    engine = dynamics.get_dynamics_engine()
    before = engine.get_current_state()
    assert watching_people.watch_a_typed_exchange("bryan", "What caused it?", "Heat.", previous_reply="It expanded.")
    assert watching_people.watch_a_typed_exchange("bryan", "How do the tides move?", "The Moon changes the pull.")
    assert [seen["her_act"] for seen in watched] == ["statement", ""]
    assert engine.get_current_state() is before
