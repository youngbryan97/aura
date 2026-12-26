from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.consciousness import agency_comparator
from core.embodiment import resistance_sandbox as sandbox_module
from core.embodiment.resistance_sandbox import ResistanceSandbox
from core.runtime.recorded_action import observed_tool_feedback


def test_resistance_sandbox_blocks_path_escape(tmp_path):
    root = tmp_path / "sandbox"
    outside = tmp_path / "escape.txt"
    sandbox = ResistanceSandbox(root)

    action = sandbox.execute_with_prediction("create", "../escape.txt", "created")

    assert action.actual_outcome == "permission_denied"
    assert action.prediction_correct is False
    assert sandbox.get_resource_pressure() > 0
    assert not outside.exists()


def test_resistance_sandbox_corrupt_state_records_receipt(monkeypatch, tmp_path):
    recorded: list[tuple[str, str, dict[str, object]]] = []
    root = tmp_path / "sandbox"
    root.mkdir()
    (root / ".sandbox_state.json").write_text("{not-json", encoding="utf-8")

    monkeypatch.setattr(
        sandbox_module,
        "record_degradation",
        lambda module, exc, **kwargs: recorded.append((module, type(exc).__name__, kwargs)),
    )

    sandbox = ResistanceSandbox(root)

    assert sandbox.get_prediction_accuracy() == 0.5
    assert recorded
    assert recorded[0][0] == "resistance_sandbox"
    assert recorded[0][2]["receipt_required"] is True
    assert "persisted state load failed" in str(recorded[0][2]["action"])


def test_resistance_sandbox_rejects_async_action_function(monkeypatch, tmp_path):
    recorded: list[tuple[str, str, dict[str, object]]] = []

    async def async_action():
        return "done"

    monkeypatch.setattr(
        sandbox_module,
        "record_degradation",
        lambda module, exc, **kwargs: recorded.append((module, type(exc).__name__, kwargs)),
    )

    sandbox = ResistanceSandbox(tmp_path / "sandbox")
    action = sandbox.execute_with_prediction("create", "file.txt", "created", async_action)

    assert action.actual_outcome == "unexpected:TypeError"
    assert action.error_magnitude == 0.9
    assert recorded
    assert recorded[0][1] == "TypeError"
    assert recorded[0][2]["receipt_required"] is True


@pytest.mark.parametrize("returned", ["unsuccessful", "failure:unsuccessful", "success_with_side_effects", False, 0])
def test_exact_prediction_is_registered_before_dispatch(monkeypatch, tmp_path, returned):
    comparator = agency_comparator.AgencyComparator()
    monkeypatch.setattr(agency_comparator, "_instance", comparator)
    sandbox = ResistanceSandbox(tmp_path)
    rewards = []
    monkeypatch.setattr(sandbox, "_neurochemical_feedback", lambda success, error: rewards.append(success))

    def act():
        assert comparator.get_pending_count() == 1
        return returned

    result = sandbox.execute_with_prediction("probe", "thing", "success", act)
    assert result.prediction_correct is False
    assert rewards == [False]
    assert comparator.get_pending_count() == 0
    assert comparator.get_recent_traces()[0].self_caused_fraction < 0.5
    assert ResistanceSandbox(tmp_path).get_prediction_accuracy() < 0.5


@pytest.mark.parametrize("value", [None, "", "  ", "succ\x00ess", "s" * 1001])
def test_missing_return_is_ungraded(monkeypatch, tmp_path, value):
    comparator = agency_comparator.AgencyComparator()
    monkeypatch.setattr(agency_comparator, "_instance", comparator)
    sandbox = ResistanceSandbox(tmp_path)
    result = sandbox.execute_with_prediction("probe", "thing", "success", lambda: value)
    assert result.prediction_correct is None
    assert comparator.get_pending_count() == 0
    assert not comparator.get_recent_traces()
    assert sandbox.get_snapshot()["total_actions"] == 0


@pytest.mark.parametrize(("fields", "expected"), [
    ({"ok": True}, None),
    ({"ok": False, "error": "unsuccessful"}, False),
    ({"ok": True, "effect_verified": True}, True),
    ({"ok": True, "effect_verified": True, "input_dispatched": False}, None),
    ({"ok": True, "status": "success_verified"}, None),
    ({"ok": True, "status": "success_verified", "expectation_verdict": {"passed": True}}, True),
    ({"ok": True, "effect_verified": True, "expectation_verdict": {"passed": False}}, None),
    ({"ok": True, "effect_verified": True, "result": {"status": "pending"}}, None),
    ({"ok": True, "effect_verified": True, "result": {"ok": False}}, False),
    ({"ok": True, "effect_verified": True, "result": {"verification": "unknown"}}, None),
])
def test_tool_effect_requires_verification(fields, expected):
    assert observed_tool_feedback(fields, effect_scope="unknown") is expected


@pytest.mark.asyncio
async def test_tool_feedback_follows_its_dispatch_even_on_cancellation(tmp_path, monkeypatch, service_container):
    import core.constitution as constitution
    import core.will as will
    from core.orchestrator.mixins.tool_execution import ToolExecutionMixin

    comparator = agency_comparator.AgencyComparator()
    monkeypatch.setattr(agency_comparator, "_instance", comparator)
    sandbox = ResistanceSandbox(tmp_path)
    monkeypatch.setattr(sandbox_module, "_instance", sandbox)
    monkeypatch.setattr(will, "get_will", lambda: SimpleNamespace(
        decide=lambda **kw: SimpleNamespace(is_approved=lambda: True, reason="approved"),
    ))
    monkeypatch.setattr(constitution, "get_constitutional_core", lambda *args, **kw: None)
    usage = []
    rewards = []
    work = []
    monkeypatch.setattr("core.orchestrator.mixins.tool_execution.record_work",
                        lambda name, ok, detail: work.append(ok))
    monkeypatch.setattr(sandbox, "_neurochemical_feedback", lambda success, error: rewards.append(success))
    entered = asyncio.Event()
    waiting = asyncio.Event()

    async def execute(name, args, context):
        assert comparator.get_pending_count() >= 1
        if args["query"] == "wait":
            entered.set()
            await waiting.wait()
        assert comparator.get_pending_count() == 2
        return outputs.pop(0)

    class Host(ToolExecutionMixin):
        _current_objective = "Read the requested entry"
        status = SimpleNamespace(model_dump=lambda: {})
        router = SimpleNamespace(skills={"web_search": object()}, execute=execute)
        tool_learner = SimpleNamespace(classify_task=lambda query: "lookup",
                                       record_usage=lambda name, kind, success, ms: usage.append(success))

    host = Host()
    outputs = [
        {"ok": False, "error": "unsuccessful"},
        {"ok": True, "status": "deferred"},
        {"ok": True, "verification": "unconfirmed"},
        {"ok": True, "result": {"status": "planning_only"}},
        {"ok": "false"},
        {"ok": True},
    ]
    blocked = asyncio.create_task(host.execute_tool("web_search", {"query": "wait"}, origin="user"))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        for index in range(len(outputs)):
            await host.execute_tool("web_search", {"query": str(index)}, origin="user")
            assert comparator.get_pending_count() == 1
    finally:
        blocked.cancel()
        with pytest.raises(asyncio.CancelledError):
            await blocked
    assert comparator.get_pending_count() == 0
    assert rewards == usage == [False, True]
    assert work == [False, False, False, False, False, True]
    assert [trace.actual_state["prediction_success"] for trace in comparator.get_recent_traces()] == [0.0, 1.0]
    assert sandbox.get_snapshot()["total_actions"] == 2
