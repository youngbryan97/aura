import asyncio
import time
from types import SimpleNamespace

import pytest

from core.runtime.errors import get_degradation_tracker
from core.autonomy import research_cycle as research_module
from core.autonomy.research_cycle import ResearchCycle, ResearchRecord


def test_research_cycle_respects_background_policy_gate_before_starting(monkeypatch):
    cycle = ResearchCycle.__new__(ResearchCycle)
    cycle.orchestrator = SimpleNamespace(_last_user_interaction_time=0.0, status=SimpleNamespace(is_processing=False))
    cycle._last_cycle_mono = 0.0
    cycle._get_state = lambda: SimpleNamespace(
        motivation=SimpleNamespace(budgets={"energy": {"level": 100.0}}),
        affect=SimpleNamespace(curiosity=0.8),
        cognition=SimpleNamespace(pending_initiatives=[{"goal": "Research continuity"}]),
    )

    monkeypatch.setattr(
        "core.runtime.background_policy.background_activity_reason",
        lambda *args, **kwargs: "no_user_anchor",
    )

    assert cycle._should_run() is False


def test_research_cycle_refuses_stale_desktop_action_as_search_query():
    cycle = ResearchCycle.__new__(ResearchCycle)

    # The query helper is a module-level delegate now.
    query = research_module.research_query_for_goal(
        "Stalled goal: Please create a folder named 'Aura Live Proof' in my Documents folder "
        "and write a file named live_test.txt in it."
    )

    assert query == ""


def test_research_cycle_filters_prompt_shaped_synthesis_from_selection():
    cycle = ResearchCycle.__new__(ResearchCycle)
    state = SimpleNamespace(
        cognition=SimpleNamespace(
            pending_initiatives=[
                {
                    "goal": (
                        "SUBCONSCIOUS SYNTHESIS Concept A: autonomy Concept B: desktop "
                        "Task: 1. Analyze the concepts and produce a universal principle."
                    ),
                    "urgency": 0.99,
                    "timestamp": time.time(),
                },
                {
                    "goal": "Research how operating systems expose accessibility APIs",
                    "urgency": 0.4,
                    "timestamp": time.time() - 60,
                },
            ],
            pending_intents=[],
        )
    )

    selected = cycle._select_initiative(state)

    assert selected is not None
    assert selected["goal"] == "Research how operating systems expose accessibility APIs"


@pytest.mark.asyncio
async def test_research_cycle_suppresses_unresearchable_initiatives(monkeypatch):
    suppressed = []

    class FakeAuthority:
        async def suppress_initiatives(self, state, *, predicate, reason, source):
            suppressed.append((reason, source))
            state.cognition.pending_initiatives = [
                item for item in state.cognition.pending_initiatives if not predicate(item)
            ]
            return state, {"action": "suppressed"}

    monkeypatch.setattr(
        "core.consciousness.executive_authority.get_executive_authority",
        lambda _orchestrator=None: FakeAuthority(),
    )

    cycle = ResearchCycle.__new__(ResearchCycle)
    cycle.orchestrator = SimpleNamespace()
    cycle._last_cycle_error = None
    state = SimpleNamespace(
        cognition=SimpleNamespace(
            pending_initiatives=[
                {
                    "goal": (
                        "Stalled goal: Please create a folder named 'Aura Live Proof' "
                        "in my Documents folder and write a file named live_test.txt in it."
                    )
                },
                {"goal": "Research durable autonomy monitoring"},
            ]
        )
    )

    await cycle._suppress_unresearchable_initiatives(state)

    assert suppressed == [("research_cycle_non_research_goal_quarantined", "research_cycle")]
    assert state.cognition.pending_initiatives == [{"goal": "Research durable autonomy monitoring"}]


@pytest.mark.asyncio
async def test_research_cycle_repeated_no_findings_suppresses_goal(monkeypatch):
    suppressed = []

    class FakeAuthority:
        async def suppress_initiatives(self, state, *, predicate, reason, source):
            suppressed.append((reason, source))
            state.cognition.pending_initiatives = [
                item for item in state.cognition.pending_initiatives if not predicate(item)
            ]
            return state, {"action": "suppressed"}

    monkeypatch.setenv("AURA_RESEARCH_SUPPRESS_AFTER_FAILURES", "1")
    monkeypatch.setattr(
        "core.consciousness.executive_authority.get_executive_authority",
        lambda _orchestrator=None: FakeAuthority(),
    )

    cycle = ResearchCycle.__new__(ResearchCycle)
    cycle.orchestrator = SimpleNamespace()
    cycle._last_cycle_error = None
    cycle._goal_failure_counts = {}
    state = SimpleNamespace(
        cognition=SimpleNamespace(
            pending_initiatives=[
                {"goal": "Research durable autonomy monitoring"},
            ]
        )
    )

    await cycle._handle_no_findings(state, "Research durable autonomy monitoring", "curiosity")

    assert suppressed == [("research_cycle_repeated_no_findings", "research_cycle")]
    assert state.cognition.pending_initiatives == []


def test_research_cycle_defers_during_boot_grace(monkeypatch):
    cycle = ResearchCycle.__new__(ResearchCycle)
    cycle.orchestrator = SimpleNamespace(_last_user_interaction_time=0.0, status=SimpleNamespace(is_processing=False))
    cycle._last_cycle_mono = 0.0
    cycle._started_mono = time.monotonic()
    cycle._get_state = lambda: SimpleNamespace(
        motivation=SimpleNamespace(budgets={"energy": {"level": 100.0}}),
        affect=SimpleNamespace(curiosity=0.8),
        cognition=SimpleNamespace(pending_initiatives=[{"goal": "Research continuity"}]),
    )

    monkeypatch.setenv("AURA_RESEARCH_BOOT_GRACE_S", "300")
    monkeypatch.setattr(
        "core.runtime.background_policy.background_activity_reason",
        lambda *args, **kwargs: "",
    )

    assert cycle._should_run() is False


def test_research_cycle_defers_when_background_policy_gate_fails(monkeypatch):
    recorded = []
    monkeypatch.setattr(
        research_module,
        "_record_research_degradation",
        lambda error, **kwargs: recorded.append((error, kwargs)),
    )

    cycle = ResearchCycle.__new__(ResearchCycle)
    cycle.orchestrator = SimpleNamespace(_last_user_interaction_time=0.0, status=SimpleNamespace(is_processing=False))
    cycle._last_cycle_mono = 0.0
    cycle._started_mono = time.monotonic() - 1000
    cycle._last_cycle_error = None
    cycle._get_state = lambda: SimpleNamespace(
        motivation=SimpleNamespace(budgets={"energy": {"level": 100.0}}),
        affect=SimpleNamespace(curiosity=0.8),
        cognition=SimpleNamespace(pending_initiatives=[{"goal": "Research continuity"}]),
    )

    monkeypatch.setenv("AURA_RESEARCH_BOOT_GRACE_S", "0")
    monkeypatch.setattr(
        "core.runtime.background_policy.background_activity_reason",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("policy offline")),
    )

    assert cycle._should_run() is False
    assert cycle._last_cycle_error == "RuntimeError: policy offline"
    assert recorded[0][1]["action"] == (
        "deferred autonomous research because background policy gate was unavailable"
    )


def test_research_cycle_save_record_keeps_memory_copy_when_history_append_fails(
    monkeypatch,
    tmp_path,
):
    recorded = []
    monkeypatch.setattr(
        research_module,
        "_record_research_degradation",
        lambda error, **kwargs: recorded.append((error, kwargs)),
    )

    cycle = ResearchCycle.__new__(ResearchCycle)
    cycle._record_path = tmp_path
    cycle._last_cycle_error = None
    # The fields the constructor sets. A fixture that fills them by hand
    # drifts the moment one is added; these are the history chain and its
    # lock (CP126 9e6e006e).
    from core.autonomy.research_history import ResearchHistory

    cycle._history_store = ResearchHistory(tmp_path)
    record = ResearchRecord(
        record_id="abc123",
        drive="curiosity",
        goal="Research continuity",
        findings=["Continuity depends on replayable records."],
        identity_impact="I remember why durability matters.",
        affect_before={},
        affect_after={},
    )

    cycle._save_record(record)

    assert cycle._last_cycle_error.startswith("IsADirectoryError:")
    assert recorded[0][1]["action"] == (
        "kept in-memory research record after durable history append failed"
    )


@pytest.mark.asyncio
async def test_research_cycle_extract_findings_falls_back_when_her_reader_cannot_read(monkeypatch):
    """Without her grammar or encoder the findings are the content's own sentences, and her model is not asked."""

    def no_model(name, default=None):
        if name == "aura_kernel":
            raise AssertionError("her model was asked for the findings")
        return default

    monkeypatch.setattr("core.container.ServiceContainer.get", no_model)
    monkeypatch.setattr(
        "core.cognition.what_a_text_says_toward.statements_toward", lambda goal, text, *, at_most: None
    )

    cycle = ResearchCycle.__new__(ResearchCycle)
    result = await cycle._extract_findings(
        "A replayable log gives external evaluators enough detail to reproduce decisions.",
        "Research replayable evaluation logs",
    )

    assert result == [
        "A replayable log gives external evaluators enough detail to reproduce decisions"
    ]


@pytest.mark.asyncio
async def test_research_cycle_findings_are_the_statements_her_reader_finds(monkeypatch):
    seen = {}

    def reader(goal, text, *, at_most):
        seen.update(goal=goal, at_most=at_most)
        return ["Logs that replay let evaluators reproduce a decision."]

    monkeypatch.setattr("core.cognition.what_a_text_says_toward.statements_toward", reader)
    cycle = ResearchCycle.__new__(ResearchCycle)
    result = await cycle._extract_findings(
        {"answer": "Menu. Logs that replay let evaluators reproduce a decision.", "evidence_boundary": "parametric_only"},
        "Research replayable evaluation logs",
    )

    assert seen == {"goal": "Research replayable evaluation logs", "at_most": research_module.MOST_FINDINGS}
    assert result == [research_module.PARAMETRIC_PREFIX + "Logs that replay let evaluators reproduce a decision."]


@pytest.mark.asyncio
async def test_start_research_daemon_registers_recoverable_service_policy(
    service_container,
    monkeypatch,
):
    monkeypatch.setenv("AURA_RESEARCH_BOOT_GRACE_S", "300")

    cycle = await research_module.start_research_daemon(SimpleNamespace())
    try:
        desc = service_container._services["research_cycle"]
        assert desc.required is True
        assert desc.failure_policy == "degrade_with_receipt"
        assert "full desktop autonomy" in desc.required_for
        assert cycle.is_alive() is True
    finally:
        await cycle.stop()


@pytest.mark.asyncio
async def test_research_cycle_start_recovers_dead_daemon_task(monkeypatch):
    async def failed_daemon():
        failed_daemon.calls = getattr(failed_daemon, "calls", 0) + 1
        raise RuntimeError("research timeout")

    old_task = asyncio.create_task(failed_daemon(), name="aura.research_cycle")
    await asyncio.sleep(0)

    release = asyncio.Event()

    async def replacement_daemon():
        await release.wait()

    cycle = ResearchCycle.__new__(ResearchCycle)
    cycle._running = True
    cycle._task = old_task
    cycle._daemon = replacement_daemon

    await cycle.start()
    try:
        assert cycle._task is not old_task
        assert cycle.is_alive() is True
    finally:
        release.set()
        await cycle.stop()


def test_recording_a_degradation_does_not_rewrite_the_failure_policy(service_container):
    """CP126 ``846a5eac`` — a service does not get to set its own policy.

    The degradation helper reached into ``ServiceContainer._lock`` and
    ``_services`` and rewrote its own descriptor from fail-closed to
    degrade_with_receipt every time it recorded a fault. That bypassed
    registration ownership and masked the root service failure, and it was
    unnecessary: ``start_research_daemon`` already registers the service
    with ``failure_policy="degrade_with_receipt"``.
    """
    get_degradation_tracker().reset()
    service_container.register_instance(
        "research_cycle",
        object(),
        required=True,
        failure_policy="fail-closed",
    )

    research_module._record_research_degradation(
        TimeoutError("temporary search timeout"),
        action="deferred one background research cycle after a bounded timeout",
    )

    desc = service_container._services["research_cycle"]
    assert desc.failure_policy == "fail-closed", (
        "the module rewrote a descriptor it does not own"
    )
    records = get_degradation_tracker().recent(subsystem="research_cycle", limit=1)
    assert records
    assert records[-1].severity == "warning"


def test_the_registration_declares_the_policy_the_module_used_to_self_heal():
    """Where the policy belongs: stated once, by whoever registers it."""
    import inspect

    source = inspect.getsource(research_module.start_research_daemon)
    assert 'failure_policy="degrade_with_receipt"' in source


def test_a_lost_initiative_failure_requests_a_receipt():
    """CP126 ``a12f95c0`` — a required service's failure left no evidence."""
    assert research_module._needs_receipt(
        "ended research attempt without integration after the cycle deadline"
    )
    assert research_module._needs_receipt("could not return the autotelic intent to the queue")
    assert not research_module._needs_receipt("continued with a cached result")
