"""What the runtime says to a model is never served as her answer.

LIVE, 2026-10-28, seed 89's reports run. A warm-up turn asked her to "Write
today's plan into notes.txt." Her reading chose file_operation, the one
capability offered, and the handoff called it on the request alone: with no
arguments. The authority check could not name an action, ranked the call at
the skill's worst scope, and refused it. The refusal's text, written for the
model that made the call, came back as her reply:

    'file_operation' with action 'unspecified' needs state_mutation authority;
    this turn has read_write_artifacts. Ask for it explicitly, or use an action
    that stays within scope.

It was stored in 21 of her memories, recalled into later prompts, and given as
her answer in a measured report anchor.

Two faults, and a third of the same kind. A capability whose schema needs
arguments was called with none. A refusal became the content of the turn. And
the tool loop, out of turns, returned a sentence of its own ("I ran out of
reasoning steps.") or its last tool call as the answer.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from core.brain.inference_gate import InferenceGate

_LIVE_REFUSAL = {
    "ok": False,
    "status": "refused",
    "error": (
        "'file_operation' with action 'unspecified' needs state_mutation "
        "authority; this turn has read_write_artifacts. Ask for it explicitly, "
        "or use an action that stays within scope."
    ),
    "engine": "capability_engine",
}

_FILE_OPERATION = {
    "name": "file_operation",
    "parameters": {
        "type": "object",
        "properties": {"action": {"type": "string"}, "path": {"type": "string"}},
        "required": ["action", "path"],
    },
}

_REPAIR = {
    "name": "repair_a_program",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
}


class _Client:
    def __init__(self, result: dict[str, Any]):
        self.result = result
        self.calls: list[dict[str, Any]] = []

    async def think_and_act(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return self.result


@pytest.fixture
def gate() -> InferenceGate:
    return InferenceGate.__new__(InferenceGate)


def _answer(gate: Any, client: Any, prompt: str) -> str | None:
    return asyncio.run(
        gate._tool_grounded_answer(client, visible=prompt, timeout_s=30.0)
    )


def _call_the_one(
    monkeypatch, *, refusal=None, executed=None, served=lambda *args: None,
    name="file_operation", arguments=None,
) -> dict[str, Any]:
    from core.brain import inference_gate_living_context as living

    class _Engine:
        async def execute(self, name, args, context):
            return executed

    monkeypatch.setattr("core.brain.llm.mlx_client._refuse_action_beyond_authority", lambda *a: refusal)
    monkeypatch.setattr("core.container.ServiceContainer.get", lambda *a, **k: _Engine())
    monkeypatch.setattr("core.brain.requests_by_meaning.served", served)
    return asyncio.run(living._call_the_one(name, "Write today's plan into notes.txt.", {},
                                           arguments={"path": "notes.txt"} if arguments is None else arguments))


def test_the_live_refusal_is_not_her_answer(monkeypatch):
    result = _call_the_one(monkeypatch, refusal=dict(_LIVE_REFUSAL))
    assert result["content"] == ""
    # The record of the call keeps what the refusal said.
    assert result["tool_calls"][0]["ok"] is False
    assert "needs state_mutation authority" in result["tool_calls"][0]["result"]


def test_an_error_is_not_her_answer(monkeypatch):
    result = _call_the_one(monkeypatch, executed={"ok": False, "error": "file_operation is unavailable"})
    assert result["content"] == ""
    assert result["tool_calls"][0]["ok"] is False


def test_what_a_capability_produced_reaches_her_as_her_call_not_as_her_words(monkeypatch):
    """LIVE 17 November 2026, 07:34: a capability's own summary stood as her draft, was read as cut off, and the turn
    ended on the runtime's apology. What it produced is her call's result; the reply is hers."""
    result = _call_the_one(monkeypatch, executed={"ok": True, "summary": "Mended: the ball now bounces."})
    assert result["content"] == ""
    assert result["tool_calls"][0]["ok"] is True
    assert "Mended: the ball now bounces." in str(result["tool_calls"][0]["result"])


@pytest.mark.parametrize("payload, observed", [
    ({"ok": True}, False),
    ({"ok": True, "effect_verified": True}, True),
    ({"ok": True, "effect_verified": True, "simulated": True}, False),
])
def test_the_native_receipt_preserves_the_adapter_verification(monkeypatch, payload, observed):
    result = _call_the_one(monkeypatch, executed=payload)
    assert result["tool_calls"][0]["effect_observed"] is observed


@pytest.mark.parametrize(("status", "limited", "success"), [(200, False, True), (200, True, False), (404, False, False)])
def test_http_receipt_keeps_response_status_when_the_body_also_has_text(monkeypatch, status, limited, success):
    result = _call_the_one(
        monkeypatch, name="http_request", arguments={"url": "https://example.org", "method": "GET"},
        executed={
            "ok": success, "response_received": True, "status": status, "truncated": limited,
            "text": "response body", "content_type": "text/plain", "effect_verified": success,
        },
    )
    call, = result["tool_calls"]
    assert call["observed_content"].startswith(f"HTTP {status}\ntext/plain")
    assert ("response body" in call["observed_content"]) is success
    assert call["effect_observed"] is success
    assert result["content"] == ""


def test_unresolved_effect_does_not_reinforce_a_capability_match(monkeypatch):
    taught = []
    result = _call_the_one(
        monkeypatch,
        executed={"ok": True, "effect_verified": True, "manual_reconciliation_required": True},
        served=lambda *args: taught.append(args),
    )

    assert result["tool_calls"][0]["ok"] is False
    assert result["tool_calls"][0]["effect_observed"] is False
    assert taught == []


@pytest.mark.asyncio
@pytest.mark.parametrize("first_outcome", ["timeout", "no_dispatch", "unresolved"])
async def test_native_foreground_dispatch_keeps_the_attempt_in_the_exact_turn(
    monkeypatch, first_outcome,
):
    from core.brain.inference_gate_living_context import _call_the_one as dispatch
    from core.conversation.surface_disposition import begin_turn_tool_receipts
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody

    calls = []

    class Engine:
        async def execute(self, name, args, context):
            calls.append(args)
            if len(calls) == 1 and first_outcome == "timeout":
                raise TimeoutError
            if first_outcome == "no_dispatch":
                return {"ok": False, "input_dispatched": False}
            return {"ok": True, "result": {"manual_reconciliation_required": True}}

    monkeypatch.setattr("core.brain.llm.mlx_client._refuse_action_beyond_authority", lambda *a: None)
    monkeypatch.setattr("core.container.ServiceContainer.get", lambda *a, **k: Engine())

    async def try_action():
        return await dispatch("file_operation", "Write a plan.", {}, arguments={"path": "notes.txt"})

    with bind_turn_evidence_custody(session_id="s", turn_id="first"):
        if first_outcome == "timeout":
            with pytest.raises(TimeoutError):
                await try_action()
        else:
            await try_action()
        begin_turn_tool_receipts()
        later = await try_action()
        if first_outcome == "no_dispatch":
            assert len(calls) == 2 and "tool_calls" in later
        else:
            assert len(calls) == 1
            assert later["unbound_capability"]["reason"] == "previous_capability_attempt_owns_turn"

    with bind_turn_evidence_custody(session_id="s", turn_id="second"):
        assert "tool_calls" in await try_action()


def _one_capability(monkeypatch, name: str, definition: dict[str, Any], called: list[str]) -> None:
    async def _call(one, text, loop_context, *, arguments):
        called.append(one)
        return {"content": "mended", "tool_calls": [{"tool": one, "ok": True, "result": "mended"}]}

    monkeypatch.setattr("core.phases.response_contract.derive_capability_set", lambda _text, **_k: [name])
    monkeypatch.setattr("core.brain.llm.runtime_wiring.build_agentic_tool_map", lambda *a, **k: {name: definition})
    # Within this turn's ceiling, so what is tested is the call and not the reach.
    monkeypatch.setattr("core.brain.inference_gate._tools_within_reach", lambda tools, scopes: (tools, ()))
    monkeypatch.setattr("core.brain.inference_gate_living_context.the_one_asked_for", lambda text, tools: name)
    monkeypatch.setattr("core.brain.inference_gate_living_context._call_the_one", _call)
    monkeypatch.setattr("core.brain.inference_gate_living_context.capabilities_run_this_turn", lambda: frozenset())


def test_a_directly_requested_capability_stays_open_when_its_inputs_do_not_bind(gate, monkeypatch):
    from types import SimpleNamespace

    from core.capability_engine import SkillMetadata
    from core.skills.file_operation import FileOperationSkill

    called: list[str] = []
    _one_capability(monkeypatch, "file_operation", _FILE_OPERATION, called)
    skill = FileOperationSkill
    meta = SkillMetadata(name=skill.name, description=skill.description, input_model=skill.input_model, skill_class=skill)
    engine = SimpleNamespace(skills={skill.name: meta})
    monkeypatch.setattr("core.container.ServiceContainer.get", lambda *a, **k: engine)
    client = _Client({"content": "Written", "tool_calls": []})
    assert _answer(gate, client, "Write today's plan into notes.txt.") is None
    assert not called and not client.calls


def test_semantic_similarity_cannot_dispatch_even_a_capability_that_needs_no_inputs(gate, monkeypatch):
    from types import SimpleNamespace

    from core.runtime.turn_outcome import TurnOutcome, bind_turn

    name = "repair_a_program"
    called: list[str] = []
    schema = {"type": "object", "properties": {}, "additionalProperties": False}
    _one_capability(monkeypatch, name, {"name": name, "parameters": schema}, called)
    meta = SimpleNamespace(declares_its_arguments=True, schema_def=schema)
    monkeypatch.setattr("core.container.ServiceContainer.get",
                        lambda *args, **kwargs: SimpleNamespace(skills={name: meta}))
    monkeypatch.setattr("core.brain.inference_gate_living_context.the_one_asked_for", lambda *args: None)

    def no_model(*args):
        pytest.fail("dispatch consulted the embedding selector")

    monkeypatch.setattr("core.brain.requests_by_meaning.meant_capability", no_model)
    client = _Client({"content": "", "tool_calls": []})

    with bind_turn(TurnOutcome(origin="user")) as turn:
        result = _answer(gate, client, "Could you get this going again?")
    assert result is None
    assert not called and not client.calls
    (receipt,) = [row["payload"] for row in turn.receipts() if row["kind"] == "capability_not_dispatched"]
    assert receipt["reason"] == "unresolved_capability" and receipt["candidates"] == [name]


def test_a_capability_that_needs_none_is_still_called_on_the_request(gate, monkeypatch):
    from types import SimpleNamespace

    called: list[str] = []
    schema = {"type": "object", "properties": {}, "additionalProperties": False}
    _one_capability(monkeypatch, "repair_a_program", {"name": "repair_a_program", "parameters": schema}, called)
    meta = SimpleNamespace(declares_its_arguments=True, schema_def=schema)
    monkeypatch.setattr("core.container.ServiceContainer.get",
                        lambda *args, **kwargs: SimpleNamespace(skills={"repair_a_program": meta}))
    client = _Client({"content": "unused", "tool_calls": []})
    assert _answer(gate, client, "The game at /tmp/pong.html is broken. Fix it.") is None
    assert called == ["repair_a_program"]


def test_quoted_actions_cannot_select_a_foreground_capability(gate, monkeypatch):
    name = "repair_a_program"
    called: list[str] = []
    _one_capability(monkeypatch, name, {}, called)

    def inspect_instruction(instruction, tools):
        assert instruction.strip() == "Could you explain this example?"
        assert list(tools) == [name]
        return None

    monkeypatch.setattr("core.brain.inference_gate_living_context.the_one_asked_for", inspect_instruction)
    client = _Client({"content": "Explanation", "tool_calls": []})
    assert _answer(gate, client, 'Could you explain this example? “Repair a program.”') is None
    assert not called and not client.calls
    assert client.calls == []


def test_an_optional_schema_does_not_turn_unresolved_inputs_into_a_dispatch(gate, monkeypatch):
    from types import SimpleNamespace

    from pydantic import BaseModel

    class Repair(BaseModel):
        path: str = ""

    called: list[str] = []
    _one_capability(monkeypatch, "repair_a_program", _REPAIR, called)
    meta = SimpleNamespace(input_model=Repair)
    monkeypatch.setattr("core.container.ServiceContainer.get",
                        lambda *args, **kwargs: SimpleNamespace(skills={"repair_a_program": meta}))
    client = _Client({"content": "unused"})
    assert _answer(gate, client, "The game at /tmp/pong.html is broken. Fix it.") is None
    assert called == [] and client.calls == []


def test_the_loop_writes_no_answer_of_its_own_when_it_runs_out(monkeypatch):
    """A tool loop whose model asks for a tool every turn ends exhausted, with what ran and no words put in her mouth.
    Her step is taken once: a call that came back done is not made again because her model asks for it again."""
    from core.brain.llm.mlx_client import MLXLocalClient
    from core.container import ServiceContainer

    class Engine:
        async def execute(self, name, args, context=None, **_kwargs):
            return {"ok": True, "result": "4"}

    async def asks_again(*_args, **_kwargs):
        return '```json\n{"tool": "code_repl", "args": {"code": "print(2 + 2)"}}\n```'

    monkeypatch.setattr(ServiceContainer, "get", staticmethod(
        lambda name, default=None: Engine() if name == "capability_engine" else default))
    client = MLXLocalClient.__new__(MLXLocalClient)
    client.max_tokens, client.model_path, client.generate_text_async = 512, "her-cortex", asks_again
    tools = {"code_repl": {"description": "run code", "parameters": {"code": {"type": "string"}}}}
    out = asyncio.run(client.think_and_act("Run Python to compute 2 + 2", "", tools=tools, max_turns=3))
    # Once her steps are done the pass is offered no tools, so a call written there is not run
    # (tests/test_the_tool_loops_last_pass.py, core/brain/llm/her_steps.py).
    assert out["exhausted"] is True and out["content"] == "" and len(out["tool_calls"]) == 1
