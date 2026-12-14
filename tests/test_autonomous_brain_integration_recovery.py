import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.brain.llm import autonomous_brain_integration as brain_module
from core.brain.llm.autonomous_brain_integration import AutonomousCognitiveEngine


def _engine_with_router(router):
    engine = AutonomousCognitiveEngine.__new__(AutonomousCognitiveEngine)
    engine.llm_router = router
    engine._last_think_error_time = 0.0
    engine._agentic_semaphore = asyncio.Semaphore(1)

    async def _no_state():
        return None

    engine._get_live_state = _no_state
    return engine


@pytest.mark.asyncio
async def test_think_uses_reflex_response_after_autonomous_and_router_failures(monkeypatch):
    recorded = []
    monkeypatch.setattr(
        brain_module,
        "_record_brain_degradation",
        lambda error, **kwargs: recorded.append((error, kwargs)),
    )

    class FailingRouter:
        def __init__(self):
            self.endpoints = {}
            self.health_monitor = SimpleNamespace(is_healthy=lambda _name: False)
            self.calls = 0

        async def think(self, *_args, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("primary routing failed")
            raise OSError("fallback routing failed")

    result = await _engine_with_router(FailingRouter()).think("Explain continuity.")

    assert result["fallback"] == "reflex"
    assert result["confidence"] == 0.1
    assert "Absolute failure" not in result["content"]
    assert [entry[1]["action"] for entry in recorded] == [
        "entered standard router fallback after autonomous thinking path failed",
        "served emergency reflex response after router fallback failed",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["read", "different", "ambiguous", "pending"])
async def test_native_read_route_preserves_registration_and_turn_scope(monkeypatch, tmp_path, case):
    from core.brain.inference_gate_living_context import _ReadBinding
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.conversation.surface_disposition import turn_tool_receipts
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.pending_arguments import PendingArguments
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from core.runtime.what_this_turn_asks import Asked, hold, in_request_reading
    from core.skills.file_operation import FileOperationSkill

    tool = FileOperationSkill.name
    path = tmp_path / "notes.txt"
    path.write_text("Observed contents.", encoding="utf-8")
    said = f"Read {path}"
    arguments = {"action": "read", "path": str(path)}
    registration = SimpleNamespace(name=tool, skill_class=FileOperationSkill,
                                   input_model=FileOperationSkill.input_model, effect_scope="state_mutation")
    one = _ReadBinding(tool, registration, arguments, "")
    readings = (one,)
    if case == "ambiguous":
        readings += (_ReadBinding("other", object(), None, "Which source?"),)
    if case == "pending":
        pending = PendingArguments("read", {}, frozenset({"path"}), "Which path?")
        readings = (_ReadBinding(tool, registration, None, pending.question, pending=pending),)

    def read(visible, *, allow_default_source):
        assert visible == said and not allow_default_source
        return readings

    async def execute(name, params, context):
        assert name == tool
        assert {key: value for key, value in params.items() if value is not None} == arguments
        assert context["authorised_effect_scope"] == "read_only"
        return {"ok": True, "content": path.read_text(encoding="utf-8")}

    body = SimpleNamespace(skills={tool: registration}, execute=AsyncMock(side_effect=execute))
    monkeypatch.setattr("core.container.ServiceContainer.get",
                        lambda name, default=None: body if name == "capability_engine" else default)
    if case in {"ambiguous", "pending"}:
        monkeypatch.setattr("core.brain.inference_gate_living_context._native_read_bindings", read)
    monkeypatch.setattr("core.brain.requests_by_meaning.served", lambda *args: None)
    monkeypatch.setattr("core.brain.llm.runtime_wiring.build_agentic_tool_map", lambda *args, **kwargs: {
        tool: {"parameters": FileOperationSkill.input_model.model_json_schema()},
    })
    router = SimpleNamespace(endpoints={}, think=AsyncMock())
    engine = _engine_with_router(router)
    with (bind_shared_past_scope(SharedPastScope("session", "bryan", "owner")),
          bind_turn_evidence_custody(session_id="session", turn_id="native-read"),
          in_request_reading(), bind_turn(TurnOutcome("native-read")) as turn):
        hold(Asked(said, "read", "act"))
        tools = {"other" if case == "different" else tool: {"path": "/tmp/off-request"}}
        result = await engine.think(said, tools=tools)
        if case == "read":
            assert result["status"] == "ok" and result["content"] == "Observed contents."
            assert turn_tool_receipts()[0]["as_made"]["arguments"] == body.execute.await_args.args[1]
            body.execute.assert_awaited_once()
        else:
            assert result["status"] == "capability_open" and result["tool_calls"] == []
            payload = turn.receipts()[-1]["payload"]
            assert payload["reason"] == {
                "different": "capability_not_allowed_by_caller",
                "ambiguous": "unresolved_capability",
                "pending": "unresolved_capability_inputs",
            }[case]
            if case == "pending":
                assert payload["missing"] == ["path"]
            body.execute.assert_not_awaited()
    router.think.assert_not_awaited()
