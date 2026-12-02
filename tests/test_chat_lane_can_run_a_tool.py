"""The lane people type into can run a capability.

LIVE, 2026-08-19. Asked to run Python and report the number, with code_repl
READY, she wrote a snippet and stated an invented "Output:". Nothing ran.

The runtime has a tool loop — parse a call, bind it to the tool's advertised
schema, execute, feed the result back — reached through
``should_force_tool_handoff`` in ``llm_health_router``. The chat lane never
gets there. ``InferenceGate`` generates against the MLX client directly
(``local_client = self._mlx_client``), so the router's contract, its handoff,
and the loop behind it served every other caller and not the one people
actually type into. That is the chat-lane split: one capability, two paths,
wired to the path nobody uses.

These tests pin the properties that matter rather than the plumbing: a tool
that really ran produces an answer AND a receipt, and everything else leaves
ordinary generation alone.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from core.brain.inference_gate import InferenceGate


class _Client:
    """Stands in for the MLX client's ReAct loop."""

    def __init__(self, result: dict[str, Any]):
        self.result = result
        self.calls: list[dict[str, Any]] = []

    async def think_and_act(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return self.result


def _answer(
    gate: Any,
    client: Any,
    prompt: str,
    *,
    allow_tools: bool = True,
    completed_capability_evidence: Any = None,
) -> str | None:
    return asyncio.run(
        gate._tool_grounded_answer(
            client,
            visible=prompt,
            system_prompt="",
            timeout_s=30.0,
            allow_tools=allow_tools,
            completed_capability_evidence=completed_capability_evidence,
        )
    )


@pytest.fixture
def gate() -> InferenceGate:
    return InferenceGate.__new__(InferenceGate)


def test_a_request_needing_no_capability_never_reaches_the_tool_loop(gate, monkeypatch):
    """Ordinary conversation must not pay for this, nor be changed by it."""
    monkeypatch.setattr(
        "core.phases.response_contract.derive_capability_set", lambda _text, **_k: []
    )
    client = _Client({"content": "hello", "tool_calls": [{"tool": "code_repl"}]})
    assert _answer(gate, client, "how are you feeling today") is None
    assert client.calls == []


def test_cancelled_tool_answer_cannot_start_ordinary_fallback(gate, monkeypatch):
    monkeypatch.setattr(
        "core.phases.response_contract.derive_capability_set", lambda _text, **_k: ["code_repl"]
    )
    monkeypatch.setattr(
        "core.brain.llm.runtime_wiring.build_agentic_tool_map",
        lambda *a, **k: {"code_repl": {"name": "code_repl"}},
    )

    class CancelledClient:
        async def think_and_act(self, **kwargs):
            raise asyncio.CancelledError("user_requested_stop")

    with pytest.raises(asyncio.CancelledError, match="user_requested_stop"):
        _answer(gate, CancelledClient(), "Run Python to compute 2 + 2")


def test_runtime_stamped_completed_capability_is_not_executed_twice(gate, monkeypatch):
    from core.utils.injected_blocks import stamp_runtime_payload

    monkeypatch.setattr(
        "core.phases.response_contract.derive_capability_set",
        lambda _text, **_k: ["web_search", "search_web"],
    )
    client = _Client({"content": "unused", "tool_calls": []})
    evidence = stamp_runtime_payload(
        {
            "schema": "aura.completed_capability_evidence.v1",
            "ok": True,
            "completed_capabilities": ["web_search", "search_web"],
            "receipt_id": "search-1",
        }
    )

    assert (
        _answer(
            gate,
            client,
            "search the web for the current release",
            completed_capability_evidence=evidence,
        )
        is None
    )
    assert client.calls == []


def test_completed_capability_suppresses_only_itself(gate, monkeypatch):
    from core.utils.injected_blocks import stamp_runtime_payload

    monkeypatch.setattr(
        "core.phases.response_contract.derive_capability_set",
        lambda _text, **_k: ["web_search", "code_repl"],
    )
    offered = []

    def _build(required, **_kwargs):
        offered.append(list(required))
        return {"code_repl": {"name": "code_repl"}}

    monkeypatch.setattr(
        "core.brain.llm.runtime_wiring.build_agentic_tool_map", _build
    )
    evidence = stamp_runtime_payload(
        {
            "schema": "aura.completed_capability_evidence.v1",
            "ok": True,
            "completed_capabilities": ["web_search"],
        }
    )
    client = _Client(
        {"content": "It printed 7.", "tool_calls": [{"tool": "code_repl"}]}
    )

    assert (
        _answer(
            gate,
            client,
            "search, then calculate",
            completed_capability_evidence=evidence,
        )
        == "It printed 7."
    )
    assert offered == [["code_repl"]]


def test_unstamped_completed_capability_claim_cannot_suppress_execution(gate, monkeypatch):
    monkeypatch.setattr(
        "core.phases.response_contract.derive_capability_set",
        lambda _text, **_k: ["web_search"],
    )
    monkeypatch.setattr(
        "core.brain.llm.runtime_wiring.build_agentic_tool_map",
        lambda *a, **k: {"web_search": {"name": "web_search"}},
    )
    client = _Client({"content": "No call", "tool_calls": []})
    evidence = {
        "schema": "aura.completed_capability_evidence.v1",
        "ok": True,
        "completed_capabilities": ["web_search"],
    }

    assert (
        _answer(
            gate,
            client,
            "search the web for the current release",
            completed_capability_evidence=evidence,
        )
        is None
    )
    assert len(client.calls) == 1


def test_tool_loop_carries_runtime_stamped_grounding():
    from core.brain.llm.mlx_client import _tool_loop_evidence_messages
    from core.utils.injected_blocks import is_stamped_grounding, stamp_grounding

    evidence = stamp_grounding(
        {"role": "system", "content": "[ACTIVE GROUNDING EVIDENCE]\nverified"}
    )

    carried = _tool_loop_evidence_messages([evidence])

    assert len(carried) == 1
    assert is_stamped_grounding(carried[0])


def test_typed_no_tool_policy_prevents_capability_inference_and_execution(
    gate, monkeypatch
):
    """A continuation is an answer segment, even if its text names tools."""
    derived: list[str] = []

    def _derive(text: str, **_kwargs: Any) -> list[str]:
        derived.append(text)
        return ["improve_own_code", "code_repl"]

    monkeypatch.setattr(
        "core.phases.response_contract.derive_capability_set", _derive
    )
    client = _Client(
        {"content": "ran", "tool_calls": [{"tool": "code_repl", "ok": True}]}
    )

    assert (
        _answer(
            gate,
            client,
            "Finish the explanation of how the code path changed.",
            allow_tools=False,
        )
        is None
    )
    assert derived == []
    assert client.calls == []


def test_an_answer_with_no_tool_call_is_not_used(gate, monkeypatch):
    """The exact live failure: handed the tool, declined it, invented output."""
    monkeypatch.setattr(
        "core.phases.response_contract.derive_capability_set", lambda _text, **_k: ["code_repl"]
    )
    monkeypatch.setattr(
        "core.brain.llm.runtime_wiring.build_agentic_tool_map",
        lambda *a, **k: {"code_repl": {"name": "code_repl"}},
    )
    client = _Client({"content": "Output: 7", "tool_calls": []})
    assert _answer(gate, client, "run some python") is None


def test_an_answer_that_stands_on_a_read_the_turn_already_made_is_used(gate, monkeypatch):
    """LIVE 2026-09-21: the chat preflight had loaded CLAUDE.md into the
    prompt, the model quoted the rule it was asked for, and the gate threw
    the answer away because no tool had been called."""
    monkeypatch.setattr(
        "core.phases.response_contract.derive_capability_set",
        lambda _text, **_k: ["file_operation"],
    )
    monkeypatch.setattr(
        "core.brain.llm.runtime_wiring.build_agentic_tool_map",
        lambda *a, **k: {"file_operation": {"name": "file_operation"}},
    )
    monkeypatch.setattr(
        "core.conversation.surface_disposition.turn_tool_receipts",
        lambda: (
            {
                "tool": "file_operation",
                "action": "read",
                "ok": True,
                "object_ref": "CLAUDE.md",
                "observed_content": "0010: **Never kill, restart, or port-collide with it.**",
            },
        ),
    )
    quoted = "The first rule says: never kill, restart, or port-collide with it."
    client = _Client({"content": quoted, "tool_calls": []})
    assert _answer(gate, client, "read CLAUDE.md and tell me the first rule") == quoted


def test_a_read_receipt_with_nothing_in_it_grounds_nothing(gate, monkeypatch):
    monkeypatch.setattr(
        "core.phases.response_contract.derive_capability_set",
        lambda _text, **_k: ["file_operation"],
    )
    monkeypatch.setattr(
        "core.brain.llm.runtime_wiring.build_agentic_tool_map",
        lambda *a, **k: {"file_operation": {"name": "file_operation"}},
    )
    monkeypatch.setattr(
        "core.conversation.surface_disposition.turn_tool_receipts",
        lambda: ({"tool": "file_operation", "action": "read", "ok": True, "object_ref": "x"},),
    )
    client = _Client({"content": "The file says 7.", "tool_calls": []})
    assert _answer(gate, client, "read x and tell me") is None


def test_a_tool_that_ran_produces_the_answer(gate, monkeypatch):
    monkeypatch.setattr(
        "core.phases.response_contract.derive_capability_set", lambda _text, **_k: ["code_repl"]
    )
    monkeypatch.setattr(
        "core.brain.llm.runtime_wiring.build_agentic_tool_map",
        lambda *a, **k: {"code_repl": {"name": "code_repl"}},
    )
    client = _Client(
        {"content": "It printed 7.", "tool_calls": [{"tool": "code_repl", "ok": True}]}
    )
    assert _answer(gate, client, "run some python") == "It printed 7."
    assert client.calls and client.calls[0]["tools"] == {"code_repl": {"name": "code_repl"}}


def test_tool_answer_records_its_resident_model_attribution(gate, monkeypatch):
    monkeypatch.setattr(
        "core.phases.response_contract.derive_capability_set",
        lambda _text, **_k: ["code_repl"],
    )
    monkeypatch.setattr(
        "core.brain.llm.runtime_wiring.build_agentic_tool_map",
        lambda *a, **k: {"code_repl": {"name": "code_repl"}},
    )
    client = _Client(
        {"content": "It printed 7.", "tool_calls": [{"tool": "code_repl"}]}
    )
    client.model_path = "/models/Qwen3.8-27B-4bit"
    attributed = []
    gate._record_client_generation_metadata = lambda *args, **kwargs: attributed.append(
        (args, kwargs)
    )

    assert _answer(gate, client, "run some python") == "It printed 7."
    assert len(attributed) == 1
    _args, kwargs = attributed[0]
    assert kwargs["success"] is True
    assert kwargs["generation_metadata"]["provider"] == "mlx_local"
    assert kwargs["generation_metadata"]["tool_loop"] is True


def test_a_failing_tool_loop_falls_back_to_ordinary_generation(gate, monkeypatch):
    """Never turn a working answer into no answer."""
    monkeypatch.setattr(
        "core.phases.response_contract.derive_capability_set", lambda _text, **_k: ["code_repl"]
    )
    monkeypatch.setattr(
        "core.brain.llm.runtime_wiring.build_agentic_tool_map",
        lambda *a, **k: {"code_repl": {"name": "code_repl"}},
    )

    class _Boom:
        async def think_and_act(self, **_kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("worker died")

    assert _answer(gate, _Boom(), "run some python") is None


def test_no_tool_definition_means_no_loop(gate, monkeypatch):
    monkeypatch.setattr(
        "core.phases.response_contract.derive_capability_set", lambda _text, **_k: ["code_repl"]
    )
    monkeypatch.setattr(
        "core.brain.llm.runtime_wiring.build_agentic_tool_map", lambda *a, **k: None
    )
    client = _Client({"content": "x", "tool_calls": [{"tool": "code_repl"}]})
    assert _answer(gate, client, "run some python") is None
    assert client.calls == []


def test_an_empty_request_is_left_alone(gate):
    assert _answer(gate, _Client({}), "   ") is None


def test_the_persons_own_words_are_what_gets_read(gate, monkeypatch):
    """Not the assembled prompt.

    The scaffold runs to thousands of characters around a request of a
    hundred, and the first wiring passed the envelope. Live, that made every
    turn derive no capability at all — the helper returned before it even
    logged, which is why the fix looked like it had not run.
    """
    seen: list[str] = []

    def _derive(text: str, **_kwargs: Any) -> list[str]:
        seen.append(text)
        return ["code_repl"]

    monkeypatch.setattr("core.phases.response_contract.derive_capability_set", _derive)
    monkeypatch.setattr(
        "core.brain.llm.runtime_wiring.build_agentic_tool_map",
        lambda *a, **k: {"code_repl": {"name": "code_repl"}},
    )
    client = _Client({"content": "7", "tool_calls": [{"tool": "code_repl"}]})
    _answer(gate, client, "run some python")
    assert seen == ["run some python"]


def test_a_turn_that_already_read_the_world_is_not_offered_the_lookups_again(gate, monkeypatch):
    """LIVE 2026-10-03: after "Google it" had read four pages, five lookup tools were offered again."""
    from core.conversation import turn_evidence_custody

    monkeypatch.setattr(
        "core.phases.response_contract.derive_capability_set",
        lambda _text, **_k: ["free_search", "grounded_search", "http_request", "local_reference_search", "search_web"],
    )
    monkeypatch.setattr(turn_evidence_custody, "turn_world_evidence", lambda: ("source 1: web, NBA.com",))
    client = _Client({"content": "unused", "tool_calls": []})
    assert _answer(gate, client, "Google it. Bam had an 83 point game") is None
    assert client.calls == []

    # A capability that changes something is still offered.
    monkeypatch.setattr(
        "core.phases.response_contract.derive_capability_set",
        lambda _text, **_k: ["web_search", "file_operation"],
    )
    offered: list[str] = []
    monkeypatch.setattr(
        "core.brain.llm.runtime_wiring.build_agentic_tool_map",
        lambda required, **k: offered.extend(required) or {},
    )
    _answer(gate, client, "save what you found to a file")
    assert offered == ["file_operation"]


def test_the_capability_plainly_asked_for_is_called_once_a_turn(gate, monkeypatch):
    """LIVE 2026-10-04: a repair called directly ran sixteen minutes and came
    back mended, and a later pass reading the same request called it twice more."""
    called: list[str] = []

    async def _call(name, text, loop_context, *, arguments):
        called.append(name)
        return {"content": "mended", "tool_calls": []}

    monkeypatch.setattr("core.phases.response_contract.derive_capability_set", lambda _text, **_k: ["repair_a_program"])
    monkeypatch.setattr("core.brain.llm.runtime_wiring.build_agentic_tool_map", lambda *a, **k: {"repair_a_program": {"name": "repair_a_program"}})
    monkeypatch.setattr("core.brain.inference_gate_living_context.the_one_asked_for", lambda text, tools: "repair_a_program")
    monkeypatch.setattr("core.brain.inference_gate_living_context._call_the_one", _call)
    monkeypatch.setattr("core.brain.inference_gate_living_context.capabilities_run_this_turn", lambda: frozenset({"repair_a_program"}))
    client = _Client({"content": "", "tool_calls": []})
    assert _answer(gate, client, "The game at /tmp/pong.html is broken. Fix it.") is None
    assert called == []


def test_a_capability_called_on_the_request_leaves_the_reply_to_her(gate, monkeypatch):
    """LIVE 17 November 2026, 07:34: system_proprioception was called on the request alone, its own summary stood as
    her draft, the reply check read it as cut off, and the turn ended on the runtime's apology. Now the hand-off offers
    no words; her ordinary generation writes the reply with the call and what it came back with in front of her."""
    receipts: list[dict[str, Any]] = []

    class _Engine:
        async def execute(self, name, args, context):
            return {"ok": True, "summary": "Processor 9.7%, memory 60.0%, thermal pressure low."}

    monkeypatch.setattr("core.phases.response_contract.derive_capability_set", lambda _text, **_k: ["system_proprioception"])
    monkeypatch.setattr("core.brain.llm.runtime_wiring.build_agentic_tool_map",
                        lambda *a, **k: {"system_proprioception": {"name": "system_proprioception"}})
    monkeypatch.setattr("core.brain.inference_gate._tools_within_reach", lambda tools, scopes: (tools, ()))
    monkeypatch.setattr("core.brain.inference_gate_living_context.the_one_asked_for", lambda text, tools: "system_proprioception")
    monkeypatch.setattr("core.brain.inference_gate_living_context.capabilities_run_this_turn", lambda: frozenset())
    monkeypatch.setattr("core.brain.llm.mlx_client._refuse_action_beyond_authority", lambda *a: None)
    monkeypatch.setattr("core.container.ServiceContainer.get", lambda *a, **k: _Engine())
    monkeypatch.setattr("core.brain.requests_by_meaning.served", lambda *a: None)
    monkeypatch.setattr("core.conversation.surface_disposition.record_tool_receipt",
                        lambda tool, **kwargs: receipts.append({"tool": tool, **kwargs}))
    client = _Client({"content": "unused", "tool_calls": []})

    assert _answer(gate, client, "Anything you notice about how you are running right now?") is None
    assert client.calls == [], "the capability was called on the request, not offered to a loop"
    assert receipts and receipts[0]["tool"] == "system_proprioception"
    assert "Processor 9.7%" in receipts[0]["observed_content"]


def test_a_declared_local_inquiry_binds_before_generation(gate, monkeypatch):
    from core.skills.local_reference import LocalReferenceInput

    tool = "local_reference_search"
    inquiry = "Look up why the Moon has phases in your local library."
    meta = SimpleNamespace(input_model=LocalReferenceInput, effect_scope="read_only", enabled=True)
    authorized = []
    executed = []

    async def execute(name, args, context):
        executed.append((name, args))
        return {"ok": True, "summary": "The visible lit fraction changes as the Moon orbits."}

    def check(engine, name, args, context):
        authorized.append((name, args))

    engine = SimpleNamespace(skills={tool: meta}, execute=execute)
    monkeypatch.setattr("core.container.ServiceContainer.get", lambda *a, **k: engine)
    monkeypatch.setattr("core.brain.llm.mlx_client._refuse_action_beyond_authority", check)
    monkeypatch.setattr("core.brain.requests_by_meaning.served", lambda *a: None)
    monkeypatch.setattr("core.phases.response_contract.derive_capability_set", lambda *a, **k: [tool])
    monkeypatch.setattr(
        "core.brain.llm.runtime_wiring.build_agentic_tool_map",
        lambda *a, **k: {tool: {"name": tool, "parameters": LocalReferenceInput.model_json_schema()}},
    )
    monkeypatch.setattr("core.brain.inference_gate_living_context.the_one_asked_for", lambda *a: tool)
    monkeypatch.setattr("core.brain.inference_gate_living_context.capabilities_run_this_turn", frozenset)
    client = _Client({"content": "", "tool_calls": []})

    _answer(gate, client, inquiry)
    assert authorized == executed == [(tool, {"query": inquiry, "limit": 5})]
    assert client.calls == []
