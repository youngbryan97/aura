"""Unavailable evidence cannot repeat an effect or become a successful check."""

import asyncio
import sqlite3
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.capabilities.post_action_verifier import PostActionVerifier, VerificationOutcome
from core.container import ServiceContainer
from core.planning.mission_state import Mission, MissionState, MissionStatus
from core.planning.task_graph import TaskGraph, TaskNode, TaskStatus


@pytest.fixture
def state(tmp_path):
    value = MissionState(str(tmp_path / "missions"))
    value._init_db()
    yield value
    value.close()


def install(state, node):
    graph = TaskGraph("test-mission", "create and verify a report")
    graph.add_node(node)
    mission = Mission("test-mission", graph.objective, MissionStatus.ACTIVE, graph)
    state._active_missions[mission.mission_id] = mission
    return mission


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["unavailable", "denied", "failed_after_admission", "succeeded"])
async def test_open_url_retains_the_browser_owned_outcome(state, monkeypatch, outcome):
    from core.capabilities.host_automation import AutomationReceipt

    url = "https://example.com/report"
    node = TaskNode("navigation", "open_url", params={"url": url})
    mission = install(state, node)
    monkeypatch.setattr(ServiceContainer, "get", lambda name, default=None: pytest.fail(
        "browser navigation asked for host automation"
    ) if name == "host_automation" else default)
    if outcome == "failed_after_admission":
        navigate = AsyncMock(side_effect=OSError("controller failed during navigation"))
    else:
        denied = outcome == "denied"
        navigate = AsyncMock(return_value=AutomationReceipt(
            action="open_url", target=url, adapter="test", success=not denied,
            error="authorization denied" if denied else "",
            evidence={"input_dispatched": False, "retryable": False} if denied else {},
        ))
    browser = None if outcome == "unavailable" else SimpleNamespace(open_url=navigate)
    monkeypatch.setattr(ServiceContainer, "peek", lambda name, default=None: browser
                        if name == "browser_controller" else default)

    assert await state.advance_mission(mission.mission_id) is node

    if outcome == "unavailable":
        navigate.assert_not_awaited()
    else:
        navigate.assert_awaited_once_with(url)
    if outcome in {"unavailable", "denied"}:
        assert node.status is TaskStatus.FAILED
    elif outcome == "failed_after_admission":
        assert node.status is TaskStatus.AWAITING_RECONCILIATION
        assert mission.status is MissionStatus.PAUSED
    else:
        assert node.status is TaskStatus.SUCCEEDED
        assert node.receipt_id == navigate.return_value.receipt_id


@pytest.mark.asyncio
async def test_concurrent_missions_with_the_same_objective_keep_separate_records(state, monkeypatch):
    import time

    from core.planning.task_decomposer import TaskDecomposer

    monkeypatch.setattr(time, "time", lambda: 1_796_665_000.0)
    decomposer = TaskDecomposer()
    monkeypatch.setattr(decomposer, "_get_available_apps", AsyncMock(return_value=""))
    monkeypatch.setattr(decomposer, "_get_current_state", lambda: "")
    monkeypatch.setattr(decomposer, "_cognitive_situation_for_objective", lambda *_args: {})
    monkeypatch.setattr(decomposer, "_llm_decompose", AsyncMock(return_value=[
        {"id": "read", "action": "get_screen_text", "params": {}},
    ]))
    monkeypatch.setattr(ServiceContainer, "get", lambda name, default=None: decomposer
                        if name == "task_decomposer" else default)
    monkeypatch.setattr(state, "_log_to_life_trace", lambda *_args: None)
    objective = "Read the current display"

    first, second = await asyncio.gather(state.create_mission(objective), state.create_mission(objective))
    assert first.mission_id != second.mission_id
    assert {entry["mission_id"] for entry in state.list_all_missions()} == {first.mission_id, second.mission_id}
    state._load_active_missions()
    assert state.get_mission(first.mission_id).graph.mission_id == first.mission_id
    assert state.get_mission(second.mission_id).graph.mission_id == second.mission_id


@pytest.mark.asyncio
async def test_an_empty_plan_waits_instead_of_reporting_completed_work(state, monkeypatch):
    graph = TaskGraph("unplanned", "work that has no grounded next step")
    decomposer = SimpleNamespace(decompose=AsyncMock(return_value=graph))
    monkeypatch.setattr(ServiceContainer, "get", lambda name, default=None: decomposer
                        if name == "task_decomposer" else default)

    mission = await state.create_mission(graph.objective)

    assert mission.status is MissionStatus.PAUSED
    assert "Empty task graph" in mission.error_summary
    assert graph.get_proof_bundle()["status"] == "incomplete"
    assert not graph.is_complete and not graph.is_successful
    assert await state.advance_mission(mission.mission_id) is None
    assert state.list_all_missions()[0]["status"] == "paused"


@pytest.mark.asyncio
async def test_an_invalid_dependency_cannot_run_an_unrelated_ready_step(state):
    mission = install(state, TaskNode("ready", "read_report"))
    mission.graph.add_node(TaskNode("first", "summarize_report", preconditions=["second"]))
    mission.graph.add_node(TaskNode("second", "check_summary", preconditions=["first"]))
    state._execute_node = AsyncMock()

    assert await state.advance_mission(mission.mission_id) is None

    state._execute_node.assert_not_awaited()
    assert mission.status is MissionStatus.PAUSED
    assert "Cycle detected" in mission.error_summary
    assert mission.graph.nodes["ready"].status is TaskStatus.PENDING
    assert state.list_all_missions()[0]["status"] == "paused"


@pytest.mark.asyncio
async def test_a_retained_failure_closes_dependent_steps_without_dispatch(state):
    first = TaskNode("source", "read_report", status=TaskStatus.FAILED, error="unavailable")
    mission = install(state, first)
    graph = mission.graph
    graph.add_node(TaskNode("summary", "summarize_report", preconditions=["source"]))
    graph.add_node(TaskNode("check", "verify_summary", preconditions=["summary"]))
    state._persist_mission(mission)
    state._execute_node = AsyncMock()

    assert await state.advance_mission(mission.mission_id) is None

    state._execute_node.assert_not_awaited()
    assert mission.status is MissionStatus.FAILED
    assert graph.is_complete and graph.blocked_steps == 2
    assert graph.nodes["check"].status is TaskStatus.BLOCKED
    assert "summary" in graph.nodes["check"].error
    assert "duration_ms" not in graph.nodes["check"].to_dict()
    assert state.list_all_missions()[0]["status"] == "failed"


def test_a_failed_branch_does_not_block_independent_work():
    graph = TaskGraph("branches", "inspect two reports")
    graph.add_node(TaskNode("first", "read_first"))
    graph.add_node(TaskNode("second", "read_second"))
    graph.add_node(TaskNode("summary", "summarize_first", preconditions=["first"]))

    graph.mark_failed("first", "unavailable")

    assert graph.nodes["summary"].status is TaskStatus.BLOCKED
    assert [node.task_id for node in graph.get_ready_nodes()] == ["second"]
    assert not graph.is_complete
    graph.mark_succeeded("second")
    assert graph.is_complete and not graph.is_successful


@pytest.mark.asyncio
@pytest.mark.parametrize("retryable", [True, False, None])
async def test_only_a_typed_adapter_receipt_can_schedule_a_retry(state, retryable):
    node = TaskNode("effect", "test", params={"value": "untouched"},
                    fallback_action="other", retry_count=1)
    mission = install(state, node)
    result = {
        "success": False, "input_dispatched": False, "receipt_id": "not-dispatched",
        "error": "timeout while trying to launch another app",
    }
    if retryable is not None:
        result["retryable"] = retryable
    seen = []

    async def execute(current, _graph):
        assert current.receipt_id == "" and current.result is None
        seen.append((current.action, dict(current.params)))
        return result

    state._execute_node = execute
    assert await state.advance_mission(mission.mission_id) is node
    assert node.result == result
    if retryable is True:
        assert node.status is TaskStatus.PENDING
        assert node.retries_used == 1
        state._load_active_missions()
        retained = state.get_mission(mission.mission_id).graph.nodes[node.task_id]
        assert retained.status is TaskStatus.PENDING and retained.receipt_id == "not-dispatched"
        assert await state.advance_mission(mission.mission_id) is retained
        assert retained.status is TaskStatus.FAILED and retained.retries_used == 1
        assert seen == [("test", {"value": "untouched"})] * 2
    else:
        assert node.status is TaskStatus.FAILED
        assert node.retries_used == 0
        assert seen == [("test", {"value": "untouched"})]


def test_terminal_skips_do_not_make_a_mission_successful():
    graph = TaskGraph("skipped", "inspect")
    graph.add_node(TaskNode("inspect", "read_report", critical=False))
    assert not graph.is_successful
    graph.mark_skipped("inspect")
    assert graph.is_complete
    assert graph.get_proof_bundle()["status"] == "failed"
    assert graph.get_failure_summary() == "No task completed successfully."


@pytest.mark.asyncio
async def test_real_file_verification_survives_restart_without_repeating_effect(state, tmp_path, monkeypatch):
    target = tmp_path / "report.txt"
    expected = "full-content-" * 100
    node = TaskNode("write", "create_text_file", params={"path": str(target), "content": expected},
                    verification="file_has_content", verification_args={"path": str(target), "contains": expected})
    mission = install(state, node)
    original = state._execute_node
    state._execute_node = AsyncMock(wraps=original)
    offline = SimpleNamespace(verify=AsyncMock(side_effect=RuntimeError("observer offline")))
    monkeypatch.setattr(ServiceContainer, "get", lambda name, default=None: offline if name == "post_action_verifier" else default)
    await state.advance_mission(mission.mission_id)
    assert target.read_text() == expected
    assert node.status == TaskStatus.AWAITING_VERIFICATION
    assert node.verification_result["checked"] is False
    state._execute_node.assert_awaited_once()
    state.close()

    restarted = MissionState(str(state._data_dir))
    restarted._init_db()
    restarted._load_active_missions()
    try:
        restored = restarted._active_missions[mission.mission_id].graph.nodes["write"]
        assert restored.params["content"] == expected
        assert restored.verification_args == node.verification_args
        assert restored.result == node.result
        restarted._execute_node = AsyncMock(side_effect=AssertionError("must not repeat write"))
        verifier = PostActionVerifier()
        monkeypatch.setattr(ServiceContainer, "get", lambda name, default=None: verifier if name == "post_action_verifier" else default)
        await restarted.advance_mission(mission.mission_id)
        assert restored.status == TaskStatus.SUCCEEDED
        assert restored.verification_result["conclusive_success"] is True
        assert restored.error == ""
        restarted._execute_node.assert_not_awaited()
    finally:
        restarted.close()


@pytest.mark.asyncio
async def test_measured_mismatch_pauses_for_reconciliation(state, tmp_path, monkeypatch):
    target = tmp_path / "file.txt"
    node = TaskNode("write", "create_text_file", params={"path": str(target), "content": "actual"},
                    verification="file_has_content", verification_args={"path": str(target), "contains": "expected"})
    mission = install(state, node)
    verifier = PostActionVerifier()
    monkeypatch.setattr(ServiceContainer, "get", lambda name, default=None: verifier if name == "post_action_verifier" else default)
    await state.advance_mission(mission.mission_id)
    assert node.status is TaskStatus.AWAITING_RECONCILIATION
    assert mission.status is MissionStatus.PAUSED
    assert node.verification_result["checked"] is True
    assert node.verification_result["outcome"] == "measured_mismatch"
    assert await state.advance_mission(mission.mission_id) is None
    assert target.read_text() == "actual"


@pytest.mark.asyncio
async def test_omitted_check_is_not_measured_success(state):
    node = TaskNode("noop", "noop", verification="true")
    assert await state._verify_node(node)
    assert node.verification_result["outcome"] == "not_requested"
    assert node.verification_result["checked"] is False
    assert node.verification_result["conclusive_success"] is False
    verifier = PostActionVerifier()
    assert (await verifier.verify("true")).success
    assert verifier.get_status()["success_rate"] is None


@pytest.mark.asyncio
async def test_unknown_predicate_and_host_failure_are_unavailable(monkeypatch):
    from core.capabilities import host_automation
    verifier = PostActionVerifier()
    missing = await verifier.verify("unknown")
    assert missing.infrastructure_failed and not missing.checked
    host = SimpleNamespace(get_frontmost_app=AsyncMock(return_value=SimpleNamespace(
        success=False, result="Notes", error="automation permission denied")))
    monkeypatch.setattr(host_automation, "get_host_automation", lambda: host)
    failure = await verifier.verify("app_is_frontmost", {"name": "Notes"})
    assert failure.outcome == VerificationOutcome.UNAVAILABLE
    assert verifier.get_status()["measured_verifications"] == 0


@pytest.mark.asyncio
async def test_failed_observation_process_is_not_a_measured_mismatch(monkeypatch):
    from core.capabilities import post_action_verifier
    process = SimpleNamespace(returncode=1, communicate=AsyncMock(return_value=(b"/expected.png", b"denied")))
    monkeypatch.setattr(post_action_verifier, "get_subprocess_gateway", lambda: SimpleNamespace(
        spawn_async=AsyncMock(return_value=process)))
    result = await PostActionVerifier().verify("wallpaper_is", {"path": "/expected.png"})
    assert result.infrastructure_failed and not result.success and not result.checked
    process.communicate.assert_awaited_once()
    assert "exited 1" in result.evidence


@pytest.mark.asyncio
async def test_cancelled_observation_keeps_receipt_and_can_be_retried(state, monkeypatch):
    node = TaskNode("effect", "test", verification="file_exists", verification_args={"path": "missing"})
    mission = install(state, node)
    state._execute_node = AsyncMock(return_value={"success": True, "receipt_id": "effect-1"})
    entered = asyncio.Event()
    async def waiting(*args):
        entered.set()
        await asyncio.Event().wait()
    verifier = SimpleNamespace(verify=waiting)
    monkeypatch.setattr(ServiceContainer, "get", lambda name, default=None: verifier if name == "post_action_verifier" else default)
    task = asyncio.create_task(state.advance_mission(mission.mission_id))
    await entered.wait()
    assert await state.advance_mission(mission.mission_id) is None
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert node.status == TaskStatus.AWAITING_VERIFICATION
    assert node.receipt_id == "effect-1" and node.result["success"] is True
    assert not state._advancing
    state._execute_node.assert_awaited_once()


def test_task_persistence_keeps_full_contract_but_public_view_stays_small():
    graph = TaskGraph("m", "goal")
    node = TaskNode("n", "action", params={"secret": "not public"},
                    verification_args={"path": "/exact/path"}, timeout_s=121,
                    result={"payload": "x" * 1000}, status=TaskStatus.AWAITING_VERIFICATION,
                    rollback_action="undo", rollback_params={"exact": [1, 2]},
                    fallback_action="alternate", retry_count=4)
    graph.add_node(node)
    restored = TaskGraph.from_json(graph.to_json()).nodes["n"]
    assert restored == node
    assert "verification_args" not in node.to_dict()
    assert len(node.to_dict()["result"]["payload"]) == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_observation_process_is_reaped_on_timeout_or_cancellation(monkeypatch, cancel):
    from core.capabilities import post_action_verifier
    entered = asyncio.Event()
    async def wait():
        entered.set()
        await asyncio.Event().wait()
    process = SimpleNamespace(communicate=wait)
    cleanup = AsyncMock(return_value=(b"", b""))
    monkeypatch.setattr(post_action_verifier, "_terminate_async_process_group", cleanup)
    task = asyncio.create_task(PostActionVerifier._communicate(process, 10 if cancel else 0.01))
    await entered.wait()
    if cancel:
        task.cancel()
    with pytest.raises(asyncio.CancelledError if cancel else TimeoutError):
        await task
    cleanup.assert_awaited_once_with(process, grace_s=0.5)


@pytest.mark.asyncio
@pytest.mark.parametrize("after_effect", [False, True])
async def test_storage_failure_cannot_repeat_an_effect(state, monkeypatch, after_effect):
    node = TaskNode("effect", "test")
    mission = install(state, node)
    state._execute_node = AsyncMock(return_value={"success": True, "receipt_id": "effect-1"})
    state._verify_node = AsyncMock(return_value=True)
    persist = state._persist_mission
    calls = 0
    def failing(value):
        nonlocal calls
        calls += 1
        if calls == (2 if after_effect else 1):
            raise sqlite3.OperationalError("disk full")
        persist(value)
    monkeypatch.setattr(state, "_persist_mission", failing)
    with pytest.raises(sqlite3.OperationalError):
        await state.advance_mission(mission.mission_id)
    assert node.status == (TaskStatus.AWAITING_VERIFICATION if after_effect else TaskStatus.PENDING)
    state._verify_node.assert_not_awaited()
    await state.advance_mission(mission.mission_id)
    state._execute_node.assert_awaited_once()
    assert node.status == TaskStatus.SUCCEEDED


@pytest.mark.asyncio
async def test_cancelled_admission_keeps_ownership_until_pending_is_checkpointed(state, monkeypatch):
    node = TaskNode("effect", "test")
    mission = install(state, node)
    state._execute_node = AsyncMock(return_value={"success": True, "receipt_id": "effect-1"})
    persisting, release = Event(), Event()
    original = state._persist_mission

    def write(value):
        if node.status is TaskStatus.RUNNING and not persisting.is_set():
            persisting.set()
            assert release.wait(timeout=5)
        original(value)

    monkeypatch.setattr(state, "_persist_mission", write)
    task = asyncio.create_task(state.advance_mission(mission.mission_id))
    try:
        assert await asyncio.to_thread(persisting.wait, 5)
        task.cancel()
        assert await state.advance_mission(mission.mission_id) is None
        state._execute_node.assert_not_awaited()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    state._execute_node.assert_not_awaited()
    assert node.status is TaskStatus.PENDING
    assert node.started_at == 0.0
    state._load_active_missions()
    restored = state.get_mission(mission.mission_id)
    assert restored.graph.nodes[node.task_id].status is TaskStatus.PENDING
    assert await state.advance_mission(mission.mission_id) is restored.graph.nodes[node.task_id]
    state._execute_node.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancelled_receipt_wait_resumes_verification_without_dispatch(state, monkeypatch):
    node = TaskNode("effect", "test", verification="file_exists")
    mission = install(state, node)
    state._execute_node = AsyncMock(return_value={"success": True, "receipt_id": "effect-1"})
    state._verify_node = AsyncMock(return_value=True)
    persisting, release = Event(), Event()
    original = state._persist_mission

    def write(value):
        if node.status is TaskStatus.AWAITING_VERIFICATION and not persisting.is_set():
            persisting.set()
            assert release.wait(timeout=5)
        original(value)

    monkeypatch.setattr(state, "_persist_mission", write)
    task = asyncio.create_task(state.advance_mission(mission.mission_id))
    try:
        assert await asyncio.to_thread(persisting.wait, 5)
        task.cancel()
        assert await state.advance_mission(mission.mission_id) is None
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    state._verify_node.assert_not_awaited()
    state._load_active_missions()
    restored = state.get_mission(mission.mission_id).graph.nodes[node.task_id]
    assert restored.status is TaskStatus.AWAITING_VERIFICATION
    assert restored.receipt_id == "effect-1"
    assert await state.advance_mission(mission.mission_id) is restored
    state._execute_node.assert_awaited_once()
    state._verify_node.assert_awaited_once_with(restored)
    assert restored.status is TaskStatus.SUCCEEDED


def test_real_database_error_is_not_hidden(state):
    mission = install(state, TaskNode("effect", "test"))
    state._conn.execute("DROP TABLE missions")
    with pytest.raises(sqlite3.OperationalError):
        state._persist_mission(mission)
    assert state.observe_health().score == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize("termination", ["timeout", "cancelled", "receipt", "crash"])
async def test_uncertain_dispatch_survives_restart_without_recovery_or_follow_on_actions(state, termination):
    node = TaskNode("effect", "test")
    mission = install(state, node)
    mission.graph.add_node(TaskNode("unrelated", "test"))
    state._verify_node = AsyncMock(return_value=True)
    if termination == "crash":
        mission.graph.mark_running(node.task_id)
        state._persist_mission(mission)
    elif termination == "cancelled":
        entered = asyncio.Event()

        async def wait(*_args):
            entered.set()
            await asyncio.Event().wait()

        state._execute_node = wait
        running = asyncio.create_task(state.advance_mission(mission.mission_id))
        await asyncio.wait_for(entered.wait(), 1.0)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
    else:
        if termination == "timeout":
            state._execute_node = AsyncMock(side_effect=TimeoutError)
        else:
            state._execute_node = AsyncMock(return_value={
                "success": False, "receipt_id": "possibly-dispatched", "manual_reconciliation_required": True,
            })
        assert await state.advance_mission(mission.mission_id) is node
    state._verify_node.assert_not_awaited()
    state.close()

    restored = MissionState(str(state._data_dir))
    restored._init_db()
    try:
        restored._load_active_missions()
        restored._execute_node = AsyncMock(side_effect=AssertionError("no effect may run"))
        active = restored.get_mission(mission.mission_id)
        pending = active.graph.nodes["effect"]
        assert active.status == MissionStatus.PAUSED
        assert pending.status == TaskStatus.AWAITING_RECONCILIATION
        assert pending.receipt_id == ("possibly-dispatched" if termination == "receipt" else "")
        assert active.graph.get_progress()["awaiting_reconciliation"] == 1
        assert restored.observe_health().score == 1.0  # checkpoint is readable, the effect is still open
        assert await restored.advance_mission(mission.mission_id) is None
        restored._execute_node.assert_not_awaited()
    finally:
        restored.close()


def test_registered_observation_and_record_invariants():
    from core.capabilities.post_action_verifier import _verification_observation
    from core.planning.task_graph import _task_record_roundtrip
    _verification_observation()
    _task_record_roundtrip()


@pytest.mark.asyncio
async def test_watcher_verifies_once_and_retries_only_failed_mission_commit(state, tmp_path, monkeypatch):
    from core.agency import proactive_agency
    from core.autonomy.autonomous_initiative_loop import AutonomousInitiativeLoop

    target = tmp_path / "verified.txt"
    content = "independently read by the verifier"
    node = TaskNode("write", "create_text_file", params={"path": str(target), "content": content},
                    verification="file_has_content", verification_args={"path": str(target), "contains": content})
    mission = install(state, node)
    state._execute_node = AsyncMock(wraps=state._execute_node)
    voice = SimpleNamespace(is_active=True, narrate_progress=AsyncMock())
    services = {
        "mission_state": state,
        "post_action_verifier": SimpleNamespace(verify=AsyncMock(side_effect=RuntimeError("observer offline"))),
        "voice_session": voice,
    }
    monkeypatch.setattr(ServiceContainer, "get", lambda name, default=None: services.get(name, default))
    redirected = AsyncMock()
    monkeypatch.setattr(proactive_agency, "get_proactive_agency",
                        lambda: SimpleNamespace(enabled=True, pursue_goal=redirected))
    watcher = AutonomousInitiativeLoop(orchestrator=SimpleNamespace())
    feed = []
    monkeypatch.setattr(watcher, "_emit_feed", lambda title, body, **_: feed.append((title, body)))

    assert await watcher._advance_active_missions_once() == 1
    assert target.read_text() == content
    assert node.status is TaskStatus.AWAITING_VERIFICATION
    assert feed[-1][1].endswith("(awaiting verification)")
    voice.narrate_progress.assert_not_awaited()
    assert await watcher._advance_active_missions_once() == 1
    assert len(feed) == 1
    redirected.assert_not_awaited()

    persist = state._persist_mission

    def fail_first_completion(mission):
        if mission.status is MissionStatus.COMPLETED:
            raise sqlite3.OperationalError("disk full")
        persist(mission)

    services["post_action_verifier"] = PostActionVerifier()
    monkeypatch.setattr(state, "_persist_mission", fail_first_completion)
    with pytest.raises(sqlite3.OperationalError, match="disk full"):
        await watcher._advance_active_missions_once()
    assert mission.status is MissionStatus.ACTIVE
    assert node.status is TaskStatus.SUCCEEDED and mission.graph.is_complete

    monkeypatch.setattr(state, "_persist_mission", persist)
    assert await watcher._advance_active_missions_once() == 1
    assert mission.status is MissionStatus.COMPLETED
    assert feed[-1][1].endswith("(completed)")
    assert await watcher._advance_active_missions_once() == 0
    state._execute_node.assert_awaited_once()
    redirected.assert_not_awaited()
