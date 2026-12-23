"""A message over HTTP is appraised once, and her page shows the feelings her state holds.

22 December 2026: ten messages to a fresh copy of her, and no appraisal
counted. Her window talks to the chat route, which never called it.
"""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace

from core.kernel import turn_door
from core.runtime.turn_outcome import TurnOutcome, bind_turn
from core.state.aura_state import AuraState
from interface.routes import inner_state

ROOT = Path(__file__).resolve().parents[1]


def test_the_message_and_the_exchange_before_it_reach_the_appraisal(monkeypatch) -> None:
    seen = []

    async def exchanges(**_):
        return [{"user": "Which rope is stronger?", "aura": "The braided one."}]

    async def appraise(person, message, *, observed_at, history):
        seen.append((person, message, [row["content"] for row in history]))

    monkeypatch.setattr(turn_door, "appraise_the_turn", appraise)

    async def turn():
        turn_door.appraise_beside_the_reply("ines", "It held all night.", earlier=exchanges)
        turn_door.appraise_beside_the_reply("ines", "   ", earlier=exchanges)
        await asyncio.sleep(0.05)

    asyncio.run(turn())
    assert seen == [("ines", "It held all night.", ["Which rope is stronger?", "The braided one."])]


def test_every_chat_turn_starts_one() -> None:
    route = next(node for node in ast.walk(ast.parse((ROOT / "interface/routes/chat.py").read_text(encoding="utf-8")))
                 if isinstance(node, ast.AsyncFunctionDef) and node.name == "api_chat")
    called = [node.func.id for node in ast.walk(route) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)]
    assert called.count("appraise_beside_the_reply") == 1
    assert "_api_chat_turn" in called


def test_a_turn_that_falls_back_to_the_other_path_is_one_event() -> None:
    with bind_turn(TurnOutcome()):
        assert turn_door._first_appraisal_of_this_turn()
        assert not turn_door._first_appraisal_of_this_turn()
    with bind_turn(TurnOutcome()):
        assert turn_door._first_appraisal_of_this_turn()


def test_the_page_reads_the_state_her_phases_write(monkeypatch) -> None:
    state = AuraState.default()
    state.affect.valence, state.affect.emotions["joy"] = 0.37, 0.6
    state.motivation.budgets["social"]["level"] = 41.0
    monkeypatch.setattr(inner_state.ServiceContainer, "get",
                        lambda name, default=None, **_: SimpleNamespace(_current=state) if name == "state_repository" else default)
    feels, wants = inner_state._as_she_is()
    assert feels["valence"] == 0.37 and feels["emotions"]["joy"] == 0.6
    assert "breakthrough" not in feels
    assert wants["social"] == 41.0


def test_with_no_state_the_page_adds_nothing(monkeypatch) -> None:
    monkeypatch.setattr(inner_state.ServiceContainer, "get", lambda name, default=None, **_: default)
    assert inner_state._as_she_is() == ({}, {})
