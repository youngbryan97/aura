"""Forced handoffs use runtime-bound capabilities before response generation."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from core.brain.llm.runtime_wiring import CapabilityHandoff, prepare_capability_handoff
from core.conversation.runtime_notice import is_the_runtimes_notice, the_runtimes_notice
from core.utils.injected_blocks import is_stamped_grounding


@pytest.mark.asyncio
@pytest.mark.parametrize("named", [False, True])
async def test_handoff_carries_native_evidence_without_requiring_chat_custody(monkeypatch, named):
    from core.skills.local_reference import LocalReferenceInput

    tool = "local_reference_search"
    visible = "Look up the origin of tides in the local library."
    if named:
        visible = f"Use {tool} to look up the origin of tides."
    messages = [{"role": "user", "content": "Previous request"}, {"role": "user", "content": visible}]
    execute = AsyncMock(return_value={"ok": True, "summary": "Tides come mainly from the Moon's gravity."})
    engine = SimpleNamespace(
        skills={tool: SimpleNamespace(effect_scope="read_only", input_model=LocalReferenceInput, enabled=True)},
        execute=execute,
    )
    monkeypatch.setattr("core.container.ServiceContainer.get", lambda *a, **kw: engine)
    monkeypatch.setattr("core.brain.llm.mlx_client._refuse_action_beyond_authority", lambda *a: None)
    monkeypatch.setattr("core.brain.requests_by_meaning.served", lambda *a: None)
    monkeypatch.setattr("core.phases.response_contract.derive_capability_set", lambda *a, **kw: [])
    monkeypatch.setattr(
        "core.brain.llm.runtime_wiring.build_agentic_tool_map",
        lambda *a, **kw: {tool: {"parameters": LocalReferenceInput.model_json_schema()}},
    )
    monkeypatch.setattr("core.brain.inference_gate_living_context.the_one_asked_for", lambda *a: tool)

    handoff = await prepare_capability_handoff(
        "Earlier messages and runtime context", messages, required_skill=tool, origin="user", budget_s=5,
    )
    assert not handoff.notice and 0 < handoff.remaining_s <= 5
    execute.assert_awaited_once()
    name, arguments, context = execute.await_args.args
    assert name == tool and arguments == {"query": visible, "limit": 5, "collection": ""}
    assert context["origin"] == "user"
    assert context["requested_by_name"] is named
    assert handoff.messages[1:] == messages and len(messages) == 2
    assert is_stamped_grounding(handoff.messages[0])
    assert "Tides come mainly from the Moon's gravity." in handoff.messages[0]["content"]
    assert '"effect_observed": false' in handoff.messages[0]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("prior_query", ["aurora light", "different input", None])
async def test_prior_tool_receipt_must_match_the_current_binding(monkeypatch, prior_query):
    from core.brain.inference_gate import InferenceGate
    from core.brain.inference_gate_living_context import _ReadBinding
    from core.conversation.surface_disposition import record_tool_receipt
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.utils.completed_capability import make_completed_capability_evidence

    name = "local_reference_search"
    registration = object()
    binding = _ReadBinding(name, registration, {"query": "aurora light"}, "")
    monkeypatch.setattr("core.brain.inference_gate_living_context._foreground_capabilities",
                        lambda *args: ([name], (binding,)))
    prepare = Mock(return_value=None)
    monkeypatch.setattr("core.brain.llm.runtime_wiring.build_agentic_tool_map", prepare)
    with bind_turn_evidence_custody(session_id="s", turn_id="t"):
        if prior_query is not None:
            record_tool_receipt(name, ok=True, action="execute", verification="ok", observed_content="Recorded reading.",
                                as_made={"id": "observe", "arguments": {"query": prior_query}, "returned": "Reading."})
        result = await InferenceGate.dispatch_foreground_capability(
            None, visible="Read the local reference about aurora light.", required_skill=name, origin="user", timeout_s=5,
            completed_capability_evidence=make_completed_capability_evidence([name], ok=True),
        )

    prepare.assert_not_called()
    if prior_query == "aurora light":
        assert result.notice is None and result.calls[0]["observed_content"] == "Recorded reading."
    else:
        assert result.notice and "could not confirm the current inputs" in result.notice
        assert result.calls == ()


@pytest.mark.asyncio
async def test_required_capability_does_not_erase_competing_native_contract(monkeypatch):
    from core.brain.inference_gate import InferenceGate
    from core.capability_engine import SkillMetadata
    from core.skills.file_operation import FileOperationSkill

    skills = {name: SkillMetadata(name=name, description=FileOperationSkill.description,
                                skill_class=FileOperationSkill, input_model=FileOperationSkill.input_model)
              for name in ("file_operation", "another_file_reader")}
    execute = AsyncMock()
    engine = SimpleNamespace(skills=skills, execute=execute)
    monkeypatch.setattr("core.container.ServiceContainer.get", lambda *a, **kw: engine)
    result = await InferenceGate.dispatch_foreground_capability(
        None, visible="Read /tmp/notes.txt", required_skill="file_operation", timeout_s=8,
    )
    assert result.notice and "More than one registered read contract" in result.notice
    assert not result.calls
    execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_handoff_timeout_does_not_compose_an_answer_to_an_unconfirmed_action(monkeypatch):
    cancelled = asyncio.Event()

    async def stall(*args, **kwargs):
        try:
            await asyncio.sleep(5)
        finally:
            cancelled.set()

    monkeypatch.setattr(
        "core.brain.inference_gate_living_context._BuildsTheLivingContext.dispatch_foreground_capability", stall,
    )
    handoff = await prepare_capability_handoff(
        "Read it.", None, required_skill="file_operation", origin="user", budget_s=0.01,
    )
    assert handoff.remaining_s == 0
    assert cancelled.is_set()
    assert is_the_runtimes_notice(handoff.notice) and "unconfirmed" in handoff.notice


@pytest.mark.asyncio
async def test_a_different_capability_does_not_satisfy_the_contract(monkeypatch):
    build = Mock(return_value=None)
    monkeypatch.setattr("core.brain.llm.runtime_wiring.build_agentic_tool_map", build)
    infer = Mock(return_value=["system_proprioception"])
    monkeypatch.setattr("core.phases.response_contract.derive_capability_set", infer)

    handoff = await prepare_capability_handoff(
        "Look up the origin of tides.", None, required_skill="web_search", origin="user", budget_s=5,
    )
    assert is_the_runtimes_notice(handoff.notice)
    infer.assert_not_called()
    assert build.call_args.args == (["web_search"],)


@pytest.mark.asyncio
@pytest.mark.parametrize("router_path", ["health", "legacy", "stream"])
@pytest.mark.parametrize("resolved", [True, False])
async def test_router_handoff_keeps_the_model_in_the_reply_path(monkeypatch, router_path, resolved):
    from core.brain import llm_health_router as health
    from core.brain.llm import llm_router as legacy

    prompt = "Look up the origin of tides in the local library."
    contract = SimpleNamespace(required_skill="local_reference_search", requires_search=False, tool_evidence_available=False)
    messages = [{"role": "user", "content": prompt}]
    composed = [{"role": "system", "content": "Measured evidence"}, *messages]
    notice = None if resolved else the_runtimes_notice("No result was available.")
    handoff = AsyncMock(return_value=CapabilityHandoff(composed, 6, notice))
    module = health if router_path == "health" else legacy

    monkeypatch.setattr(module, "prepare_runtime_payload", AsyncMock(return_value=(prompt, "", messages, contract, None)))
    monkeypatch.setattr(module, "prepare_capability_handoff", handoff)
    monkeypatch.setattr(module, "should_force_tool_handoff", lambda *a, **kw: True)

    if router_path == "health":
        router = health.HealthAwareLLMRouter()
        composer = AsyncMock(return_value={"ok": True, "text": "The measured answer"})
        monkeypatch.setattr(router, "_generate_core", composer)
        monkeypatch.setattr(router, "think_and_act", AsyncMock())
        result = await router._generate_with_metadata_gated(prompt, timeout=20, origin="user", tools={"ghost": {}})
        text = result["text"]
        if resolved:
            assert composer.await_args.args[2] == 6
            passed = composer.await_args.kwargs
    else:
        router = legacy.IntelligentLLMRouter()
        monkeypatch.setattr(router, "_try_substrate_primary", AsyncMock(return_value=None))
        monkeypatch.setattr(router, "think_and_act", AsyncMock())
        if router_path == "legacy":
            composer = AsyncMock(return_value=("The measured answer", ""))
            monkeypatch.setattr(legacy, "_think_routed_try_each_endpoint", composer)
            text = await router.think(prompt, origin="user", tools={"ghost": {}})
            if resolved:
                passed = composer.await_args.kwargs["kwargs"]
        else:
            class Adapter:
                async def generate_stream(self, prompt, **kwargs):
                    composer(**kwargs)
                    yield "The measured answer"

            composer = Mock()
            router.endpoints["test"] = SimpleNamespace(timeout=10, tier=legacy.LLMTier.PRIMARY)
            router.adapters["test"] = Adapter()
            router.stats["calls_by_endpoint"]["test"] = 0
            monkeypatch.setattr(router, "_get_ordered_endpoints", lambda *a, **kw: ["test"])
            monkeypatch.setattr(router.health_monitor, "is_healthy", lambda *_: True)
            chunks = [event.content async for event in router.generate_stream(prompt, origin="user", tools={"ghost": {}})]
            text = "".join(chunks)
            if resolved:
                passed = composer.call_args.kwargs
    handoff.assert_awaited_once()
    router.think_and_act.assert_not_awaited()
    if resolved:
        assert text == "The measured answer"
        assert passed["messages"] == composed and passed["allow_tools"] is False
        assert "tools" not in passed
    else:
        assert text == notice and not composer.called


@pytest.mark.asyncio
async def test_an_unbound_tool_request_owns_its_actual_status(monkeypatch):
    from core.brain.inference_gate import InferenceGate
    from core.runtime.turn_outcome import TurnOutcome, bind_turn

    monkeypatch.setattr(
        "core.brain.llm.runtime_wiring.build_agentic_tool_map",
        lambda *_args, **_kwargs: {"file_operation": {"scope": "read_only"}},
    )
    monkeypatch.setattr("core.brain.inference_gate._tools_within_reach", lambda tools, _scopes: (tools, []))
    refusal = {
        "tool": "file_operation",
        "reason": "unresolved_capability_inputs",
        "detail": "The runtime left file_operation open. Open inputs include path.",
    }
    monkeypatch.setattr(
        InferenceGate, "_tool_grounded_answer_part_1", AsyncMock(return_value={"unbound_capability": refusal}),
    )
    with bind_turn(TurnOutcome()) as turn:
        dispatched = await InferenceGate.dispatch_foreground_capability(
            None, visible="Read the file.", timeout_s=15, required_skill="file_operation",
        )
        assert dispatched.calls == ()
        assert dispatched.notice == refusal["detail"]
        assert is_the_runtimes_notice(dispatched.notice)
        assert turn.receipts()[-1]["payload"] == refusal


@pytest.mark.asyncio
@pytest.mark.parametrize("number_of_readers", [1, 2])
async def test_reader_diagnostics_leave_conversation_available(monkeypatch, number_of_readers):
    from core.brain.inference_gate import InferenceGate
    from core.runtime.turn_outcome import TurnOutcome, bind_turn

    registrations = {f"reader_{index}": object() for index in range(number_of_readers)}
    monkeypatch.setattr("core.cognition.invoking_herself.discoverable_skills", lambda **_: registrations)
    monkeypatch.setattr(
        "core.cognition.invoking_herself.observe_read_arguments",
        lambda *_, **_kwargs: (None, "The read contract does not cover this clause."),
    )
    prepare = Mock()
    monkeypatch.setattr("core.phases.response_contract.requested_effect_ceiling", prepare)
    with bind_turn(TurnOutcome()) as turn:
        result = await InferenceGate.dispatch_foreground_capability(
            None, visible="What happens when you don't know which source fits?", timeout_s=5,
        )
        assert result.notice is None and not result.calls
        (held,) = [row["payload"] for row in turn.receipts() if row["kind"] == "capability_not_dispatched"]
    assert held["reason"] == "unproven_capability_request"
    assert held["candidates"] == sorted(registrations)
    prepare.assert_not_called()


@pytest.mark.asyncio
async def test_foreground_preparation_times_out_without_blocking_chat_or_dispatching(monkeypatch):
    import threading

    from core.brain.inference_gate import InferenceGate
    from core.runtime.turn_outcome import TurnOutcome, bind_turn, current_turn

    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    took_worker = asyncio.Event()
    release = threading.Event()
    observations = []

    def blocked_authority(_text):
        observations.append((threading.get_ident(), current_turn()))
        loop.call_soon_threadsafe(took_worker.set)
        release.wait(5)
        return "read_only", frozenset({"read_only"})

    monkeypatch.setattr("core.phases.response_contract.requested_effect_ceiling", blocked_authority)
    monkeypatch.setattr("core.brain.inference_gate_living_context._foreground_capabilities",
                        lambda *_: (["file_operation"], ()))
    monkeypatch.setattr("core.brain.inference_gate.record_degradation", Mock())
    tool_map = Mock(return_value={"file_operation": {}})
    monkeypatch.setattr("core.brain.llm.runtime_wiring.build_agentic_tool_map", tool_map)
    dispatch = AsyncMock()
    monkeypatch.setattr(InferenceGate, "_tool_grounded_answer_part_1", dispatch)

    with bind_turn(TurnOutcome()) as turn:
        pending = asyncio.create_task(InferenceGate.dispatch_foreground_capability(
            None, visible="Read the file.", timeout_s=0.5, required_skill="file_operation",
        ))
        try:
            await asyncio.wait_for(took_worker.wait(), timeout=2)
            assert observations[0][0] != loop_thread and observations[0][1] is turn
            result = await asyncio.wait_for(pending, timeout=2)
            assert not release.is_set()
            assert result.calls == () and "timed out before dispatch" in result.notice.lower()
            (held,) = [row["payload"] for row in turn.receipts() if row["kind"] == "capability_not_dispatched"]
            assert held["reason"] == "capability_preparation_interrupted"
            assert held["input_dispatched"] is False
            dispatch.assert_not_awaited()
            tool_map.assert_not_called()
        finally:
            release.set()


@pytest.mark.asyncio
async def test_completed_read_reaches_custody_while_learning_waits(monkeypatch):
    import threading

    from core.brain.inference_gate import InferenceGate
    from core.brain.inference_gate_living_context import _ReadBinding
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody

    name = "file_operation"
    request = "Read /tmp/notes.txt"
    arguments = {"action": "read", "path": "/tmp/notes.txt"}
    registration = object()
    execute = AsyncMock(return_value={"ok": True, "summary": "Here are the notes."})
    engine = SimpleNamespace(skills={name: registration}, execute=execute)
    monkeypatch.setattr("core.container.ServiceContainer.get", lambda *_args, **_kwargs: engine)
    monkeypatch.setattr("core.brain.llm.mlx_client._refuse_action_beyond_authority", lambda *_: None)
    monkeypatch.setattr("core.brain.llm.runtime_wiring.build_agentic_tool_map", lambda *_, **__: {name: {}})
    monkeypatch.setattr("core.brain.inference_gate._tools_within_reach", lambda tools, _: (tools, ()))
    monkeypatch.setattr("core.brain.inference_gate_living_context._foreground_capabilities",
                        lambda *_: ([name], (_ReadBinding(name, registration, arguments, ""),)))
    loop = asyncio.get_running_loop()
    learning_started = asyncio.Event()
    release = threading.Event()

    def blocked_learning(said, learned_name):
        assert (said, learned_name) == (request, name)
        loop.call_soon_threadsafe(learning_started.set)
        release.wait(5)

    monkeypatch.setattr("core.brain.requests_by_meaning.served", blocked_learning)
    with bind_turn_evidence_custody(session_id="owner-test", turn_id="learning") as custody:
        try:
            async with asyncio.timeout(3):
                result = await InferenceGate.dispatch_foreground_capability(None, visible=request, timeout_s=3)
            await asyncio.wait_for(learning_started.wait(), 2)
            assert result.notice is None
            assert result.calls[0]["ok"] is True and result.calls[0]["args"] == arguments
            (receipt,) = custody.receipts()
            assert receipt["as_made"]["arguments"] == arguments
            assert "Here are the notes." in receipt["observed_content"]
            assert not release.is_set()
            execute.assert_awaited_once()
        finally:
            release.set()


@pytest.mark.asyncio
async def test_native_adapter_timeout_preserves_uncertainty_under_owned_turn(monkeypatch):
    from core.brain.inference_gate import InferenceGate
    from core.brain.inference_gate_living_context import _ReadBinding
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn

    name = "file_operation"
    registration = object()
    returned = asyncio.Event()
    cancelled = asyncio.Event()

    async def adapter(*_args, **_kwargs):
        try:
            await returned.wait()
        finally:
            cancelled.set()

    execute = AsyncMock(side_effect=adapter)
    engine = SimpleNamespace(skills={name: registration}, execute=execute)
    monkeypatch.setattr("core.container.ServiceContainer.get", lambda *_args, **_kwargs: engine)
    monkeypatch.setattr("core.brain.llm.mlx_client._refuse_action_beyond_authority", lambda *_: None)
    monkeypatch.setattr("core.brain.llm.runtime_wiring.build_agentic_tool_map", lambda *_, **__: {name: {}})
    monkeypatch.setattr("core.brain.inference_gate._tools_within_reach", lambda tools, _: (tools, ()))
    monkeypatch.setattr("core.brain.inference_gate_living_context._foreground_capabilities",
                        lambda *_: ([name], (_ReadBinding(name, registration, {"action": "read", "path": "/tmp/notes.txt"}, ""),)))
    with bind_turn(TurnOutcome()) as turn, bind_turn_evidence_custody(session_id="owner-test", turn_id="adapter-timeout"):
        try:
            async with asyncio.timeout(2):
                result = await InferenceGate.dispatch_foreground_capability(
                    None, visible="Read /tmp/notes.txt", timeout_s=0.5,
                )
        finally:
            returned.set()
        assert cancelled.is_set()
        assert result.calls == () and "could not confirm" in result.notice.lower()
        assert not [row for row in turn.receipts() if row["kind"] == "capability_not_dispatched"]
        (held,) = [row["payload"] for row in turn.receipts() if row["kind"] == "capability_dispatch_unconfirmed"]
        assert held == {"reason": "timeout", "tool": name}
        execute.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(("definition", "reason"), [
    ({}, "capability_definition_unavailable"),
    ({"local_reference_search": {}}, "capability_effect_not_admitted"),
])
async def test_required_action_keeps_its_status_when_incidental_evidence_is_available(monkeypatch, definition, reason):
    from core.brain.inference_gate import InferenceGate
    from core.runtime.turn_outcome import TurnOutcome, bind_turn

    tool = "local_reference_search"
    monkeypatch.setattr("core.brain.inference_gate_living_context._foreground_capabilities",
                        lambda *_: ([tool], ()))
    monkeypatch.setattr("core.conversation.turn_evidence_custody.turn_world_evidence", lambda: (object(),))
    monkeypatch.setattr("core.phases.response_contract.requested_effect_ceiling",
                        lambda _: ("status", frozenset({"status"})))
    monkeypatch.setattr("core.brain.llm.runtime_wiring.build_agentic_tool_map", lambda *_, **__: definition)
    monkeypatch.setattr("core.brain.inference_gate._tools_within_reach", lambda *_: ({}, [tool]))
    dispatch = AsyncMock()
    monkeypatch.setattr(InferenceGate, "_tool_grounded_answer_part_1", dispatch)
    with bind_turn(TurnOutcome()) as turn:
        outcome = await InferenceGate.dispatch_foreground_capability(
            None, visible="Look this up in your library.", timeout_s=5, required_skill=tool,
        )
        assert is_the_runtimes_notice(outcome.notice) and not outcome.calls
        assert turn.receipts()[-1]["payload"]["reason"] == reason
    dispatch.assert_not_awaited()
