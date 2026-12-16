from pathlib import Path

import pytest

from core.brain.llm.llm_router import IntelligentLLMRouter, LLMEndpoint, LLMTier
from tools.audit_degradation import analyze_file


class _FailingAsyncStream:
    def __init__(self) -> None:
        self.next_calls = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        self.next_calls += 1
        raise RuntimeError("provider unavailable")


class _FailingStreamClient:
    def __init__(self) -> None:
        self.calls = 0

    def generate_text_stream_async(self, *_args, **_kwargs):
        self.calls += 1
        self.stream = _FailingAsyncStream()
        return self.stream


class _EmptyStreamClient:
    def __init__(self) -> None:
        self.calls = 0

    async def generate_text_stream_async(self, *_args, **_kwargs):
        self.calls += 1
        yield {"type": "metadata", "provider": "empty"}
        yield "   "


class _StreamingClient:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0

    async def generate_text_stream_async(self, *_args, **_kwargs):
        self.calls += 1
        yield self.text


class _NonAgenticClient:
    def __init__(self) -> None:
        self.calls = 0

    async def think(self, *_args, **_kwargs):
        self.calls += 1
        return True, "ungrounded tool-shaped answer", {}


class _CapturingTextClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    async def generate_text_async(self, prompt: str, **kwargs):
        self.calls.append((prompt, kwargs))
        return "captured"


def test_legacy_llm_router_degradation_audit_is_clean():
    assert analyze_file(Path("core/brain/llm/llm_router.py")) == []


def test_legacy_router_tier_aliases_are_consistent_between_stream_and_think():
    assert IntelligentLLMRouter._resolve_tier("api_fast") is LLMTier.PRIMARY
    assert IntelligentLLMRouter._resolve_tier("local") is LLMTier.PRIMARY
    assert IntelligentLLMRouter._resolve_tier("api_deep") is LLMTier.SECONDARY
    assert IntelligentLLMRouter._resolve_tier("local_fast") is LLMTier.TERTIARY


@pytest.mark.asyncio
async def test_stream_provider_unavailable_fails_over_to_next_endpoint():
    router = IntelligentLLMRouter()
    failing = _FailingStreamClient()
    backup = _StreamingClient("backup stream")
    router.register_endpoint(
        LLMEndpoint(name="Primary-Test", tier=LLMTier.PRIMARY, model_name="primary", client=failing)
    )
    router.register_endpoint(
        LLMEndpoint(name="Secondary-Test", tier=LLMTier.SECONDARY, model_name="secondary", client=backup)
    )

    chunks = [event.content async for event in router.generate_stream("hello", origin="user")]

    assert chunks == ["backup stream"]
    assert failing.calls == 1
    assert failing.stream.next_calls == 1
    assert backup.calls == 1
    assert router.health_monitor.failure_counts["Primary-Test"] == 1


@pytest.mark.asyncio
async def test_empty_stream_is_not_treated_as_success_or_emitted():
    router = IntelligentLLMRouter()
    empty = _EmptyStreamClient()
    backup = _StreamingClient("recovered stream")
    router.register_endpoint(
        LLMEndpoint(name="Primary-Test", tier=LLMTier.PRIMARY, model_name="primary", client=empty)
    )
    router.register_endpoint(
        LLMEndpoint(name="Secondary-Test", tier=LLMTier.SECONDARY, model_name="secondary", client=backup)
    )

    chunks = [event.content async for event in router.generate_stream("hello", origin="user")]

    assert chunks == ["recovered stream"]
    assert empty.calls == 1
    assert backup.calls == 1
    assert router.health_monitor.failure_counts["Primary-Test"] == 1


@pytest.mark.asyncio
async def test_unowned_request_cannot_dispatch_or_fall_through_to_a_model():
    router = IntelligentLLMRouter()
    non_agentic = _NonAgenticClient()
    router.register_endpoint(
        LLMEndpoint(name="Primary-Test", tier=LLMTier.PRIMARY, model_name="primary", client=non_agentic)
    )

    result = await router.think_and_act(
        "Search the web and save a summary.",
        tools={"web_search": object()},
        origin="user",
    )

    assert result["error"] == "capability_unresolved"
    assert "needs the request from this conversation" in result["notice"]
    assert result["content"] == ""
    assert non_agentic.calls == 0


@pytest.mark.parametrize("router_kind", ["health_aware", "legacy"])
@pytest.mark.parametrize("outcome", ["receipt", "unresolved", "timeout", "reconciliation", "deadline", "disabled"])
@pytest.mark.asyncio
async def test_router_reads_through_the_same_native_authority_once(monkeypatch, router_kind, outcome):
    import time
    from unittest.mock import AsyncMock

    from core.brain.inference_gate_living_context import ForegroundDispatch, _BuildsTheLivingContext
    from core.brain.llm_health_router import EndpointHealth, HealthAwareLLMRouter

    calls = [{"id": "runtime-call-1", "tool": "file_operation", "ok": True, "result": "recorded"}]
    if outcome == "reconciliation":
        calls[0]["manual_reconciliation_required"] = True
    native = AsyncMock(
        return_value=(ForegroundDispatch(notice="no authorized read") if outcome == "unresolved"
                      else ForegroundDispatch(calls=tuple(calls))),
        side_effect=TimeoutError() if outcome == "timeout" else None,
    )
    monkeypatch.setattr(_BuildsTheLivingContext, "dispatch_foreground_capability", native)

    class Agent:
        think_and_act = AsyncMock(side_effect=AssertionError("the model was given execution authority"))

    if router_kind == "health_aware":
        router = HealthAwareLLMRouter()
        router.endpoints = {
            "Cortex": EndpointHealth(name="Cortex", url="internal", model="test", is_local=True,
                                     tier="primary", client=Agent()),
        }
    else:
        router = IntelligentLLMRouter()
        router.register_endpoint(LLMEndpoint(name="Cortex", tier=LLMTier.PRIMARY, model_name="test", client=Agent()))
    ordinary = AsyncMock(return_value="unsubstantiated fallback")
    monkeypatch.setattr(router, "think", ordinary)
    said = "Read the garden inventory."
    context = {"write_by": time.monotonic() + (-1 if outcome == "deadline" else 5)}
    result = await router.think_and_act(
        said, tools={"file_operation": {"untrusted_schema": "delete"}}, context=context,
        allow_tools=outcome != "disabled", timeout=60, origin="user",
    )

    assert result["content"] == ""
    Agent.think_and_act.assert_not_awaited()
    ordinary.assert_not_awaited()
    if outcome in ("deadline", "disabled"):
        native.assert_not_awaited()
        assert result["error"] == (
            "invalid_capability_budget" if outcome == "deadline" else "capability_request_not_admitted"
        )
        return
    native.assert_awaited_once()
    kwargs = native.await_args.kwargs
    assert kwargs["visible"] == said
    assert kwargs["bound_reads_only"] is True and kwargs["allowed_skills"] == {"file_operation"}
    assert 0 < kwargs["timeout_s"] <= 5
    if outcome == "timeout":
        assert result["manual_reconciliation_required"] is True and result["retryable"] is False
    elif outcome == "unresolved":
        assert result["notice"] == "no authorized read"
        assert result["tool_calls"] == []
    else:
        assert result["tool_calls"] == calls
        assert bool(result.get("manual_reconciliation_required")) is (outcome == "reconciliation")


@pytest.mark.parametrize("router_kind", ["health_aware", "legacy"])
@pytest.mark.asyncio
async def test_router_without_tools_can_only_generate_text(monkeypatch, router_kind):
    from unittest.mock import AsyncMock

    from core.brain.llm_health_router import HealthAwareLLMRouter

    router = HealthAwareLLMRouter() if router_kind == "health_aware" else IntelligentLLMRouter()
    ordinary = AsyncMock(return_value="A reply")
    monkeypatch.setattr(router, "think", ordinary)
    result = await router.think_and_act("A question", tool_choice="required", allow_tools=True)
    assert result == {"content": "A reply", "turns": 0, "tool_calls": []}
    ordinary.assert_awaited_once_with("A question", system_prompt="", allow_tools=False, _contract_tool_handoff=True)


@pytest.mark.asyncio
async def test_structured_system_messages_reach_client_once_and_nothing_is_written_before_them():
    router = IntelligentLLMRouter()
    client = _CapturingTextClient()
    router.register_endpoint(
        LLMEndpoint(
            name="Primary-Test",
            tier=LLMTier.PRIMARY,
            model_name="primary",
            client=client,
        )
    )
    messages = [
        {"role": "system", "content": "SYSTEM_MARKER_ALPHA"},
        {"role": "system", "content": "SYSTEM_MARKER_BETA"},
        {"role": "user", "content": "Summarize the two markers."},
    ]

    result = await router.think(messages=messages, origin="user")

    assert result == "captured"
    assert len(client.calls) == 1
    _, kwargs = client.calls[0]
    assert not kwargs.get("system_prompt")
    serialized = "\n".join(
        str(message.get("content") or "")
        for message in kwargs["messages"]
        if isinstance(message, dict)
    )
    assert serialized.count("SYSTEM_MARKER_ALPHA") == 1
    assert serialized.count("SYSTEM_MARKER_BETA") == 1
    # Who she is lives in her cortex's weights (F06): the router writes no persona in front of what it was given.
    assert serialized.count("You are Aura") == 0
