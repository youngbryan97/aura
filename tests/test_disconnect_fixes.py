"""Checks for background work admission, permissions, and volition.

1. Background enqueue gate admits trusted internal volition sources
   instead of silently dropping them.
2. macOS permission helper returns a structured report and opens the
   right Settings pane (without actually launching on non-macOS).
3. VolitionEngine produces real initiatives from drive state when the
   idle cooldowns are met.
"""

from __future__ import annotations

import platform
import time
from typing import Any

import pytest

from core.security.permission_setup import (
    PermissionReport,
    PermissionStatus,
    check_all_permissions,
    format_report,
    open_settings_pane,
)

# ---------------------------------------------------------------------------
# 1. Background enqueue gate
# ---------------------------------------------------------------------------


class AsyncCallRecorder:
    def __init__(self, return_value=None):
        self.return_value = return_value
        self.calls = []

    async def __call__(self, *args, **kwargs):
        self.calls.append({"args": args, "kwargs": kwargs})
        return self.return_value


def test_trusted_internal_origin_admitted_when_safe():
    """The fix: sensory_motor volition must not be silently dropped when
    authorization fails for infrastructure reasons.
    """
    from core.orchestrator.mixins.message_handling import MessageHandlingMixin

    class _MessageHandlingProbe(MessageHandlingMixin):
        def __init__(self) -> None:
            self.state_repo = None

        def _background_enqueue_summary(self, message: Any, origin: str) -> str:
            return f"{origin}: {str(message)[:60]}"

    probe = _MessageHandlingProbe()

    import core.constitution as constitution

    class _ConstitutionalGate:
        def approve_initiative_sync(self, *a, **kw):
            return False, "authority_gateway_unavailable"

    original = constitution.get_constitutional_core
    try:
        constitution.get_constitutional_core = lambda _=None: _ConstitutionalGate()
        ok = probe._authorize_background_enqueue_sync(
            {"content": "volition_trigger", "context": {"reason": "idle_timeout"}},
            origin="sensory_motor",
            priority=20,
        )
    finally:
        constitution.get_constitutional_core = original

    assert ok is True, "trusted internal volition must not be dropped for infra reasons"


def test_trusted_internal_origin_still_blocked_by_safety_veto():
    from core.orchestrator.mixins.message_handling import MessageHandlingMixin

    class _MessageHandlingProbe(MessageHandlingMixin):
        def __init__(self) -> None:
            self.state_repo = None

        def _background_enqueue_summary(self, message: Any, origin: str) -> str:
            return origin

    probe = _MessageHandlingProbe()

    import core.constitution as constitution

    class _ConstitutionalGate:
        def approve_initiative_sync(self, *a, **kw):
            return False, "somatic_veto: approach=-0.9"

    original = constitution.get_constitutional_core
    try:
        constitution.get_constitutional_core = lambda _=None: _ConstitutionalGate()
        ok = probe._authorize_background_enqueue_sync({}, origin="sensory_motor", priority=20)
    finally:
        constitution.get_constitutional_core = original

    assert ok is False, "safety vetoes must still block internal volition"


@pytest.mark.asyncio
async def test_internal_volition_trigger_routes_to_autonomy(orchestrator):
    autonomy_trigger = AsyncCallRecorder()
    state_machine_execute = AsyncCallRecorder()
    orchestrator._trigger_autonomous_thought = autonomy_trigger
    orchestrator.state_machine.execute = state_machine_execute

    result = await orchestrator._original_handle_incoming_logic(
        "volition_trigger",
        origin="sensory_motor",
    )

    assert result is None
    assert autonomy_trigger.calls == [{"args": (False,), "kwargs": {}}]
    assert state_machine_execute.calls == []


@pytest.mark.asyncio
async def test_internal_volition_error_signal_is_suppressed(orchestrator):
    autonomy_trigger = AsyncCallRecorder()
    state_machine_execute = AsyncCallRecorder()
    orchestrator._trigger_autonomous_thought = autonomy_trigger
    orchestrator.state_machine.execute = state_machine_execute

    result = await orchestrator._original_handle_incoming_logic(
        "volition_error: identity_violation. request contradicts self-model. reject.",
        origin="sensory_motor",
    )

    assert result is None
    assert autonomy_trigger.calls == []
    assert state_machine_execute.calls == []


def test_output_gate_blocks_volition_control_tokens():
    from core.utils.output_gate import AutonomousOutputGate

    gate = AutonomousOutputGate()

    assert gate._is_output_blocked("volition_trigger")
    assert gate._is_output_blocked("volition_error")
    assert gate._is_output_blocked(
        "volition_error: identity_violation. request contradicts self-model. reject."
    )
    assert gate._is_output_blocked(
        "thinking...\nvolition_error: identity_violation. request contradicts self-model. reject."
    )


# ---------------------------------------------------------------------------
# 2. macOS permission helper
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_check_all_permissions_runs_on_any_platform():
    report = await check_all_permissions()
    assert isinstance(report, PermissionReport)
    if platform.system() == "Darwin":
        assert report.supported is True
        assert len(report.statuses) >= 5
        for status in report.statuses:
            assert isinstance(status, PermissionStatus)
            assert status.name
            assert status.guidance
    else:
        assert report.supported is False
        assert report.all_granted is True


def test_format_report_output():
    report = PermissionReport(
        platform="Darwin",
        supported=True,
        all_granted=False,
        statuses=[
            PermissionStatus(
                name="ACCESSIBILITY",
                granted=False,
                available=True,
                guidance="Open System Settings > Privacy & Security > Accessibility",
                settings_url="x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
            ),
        ],
        missing=["ACCESSIBILITY"],
    )
    text = format_report(report)
    assert "ACCESSIBILITY" in text
    assert "not granted" in text


def test_open_settings_pane_is_safe_offline():
    # On non-Darwin this returns False without raising.
    ok = open_settings_pane("ACCESSIBILITY")
    if platform.system() != "Darwin":
        assert ok is False
    # On macOS we don't actually launch during tests, just ensure it doesn't crash.


# ---------------------------------------------------------------------------
# 3. VolitionEngine strict check
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_volition_engine_produces_initiatives_under_idle(tmp_path, monkeypatch):
    """Idle, volition offers what her records hold to be done, and with nothing held it makes nothing up: until 8
    December 2026 it drew impulses and curiosity goals at random from sentences and subjects written for her."""
    from types import SimpleNamespace

    import core.volition as volition_module
    from core.volition import VolitionEngine

    class _StatusState:
        running = True

    class _AutonomyState:
        boredom = 0.6
        duty = 0.3
        curiosity = 0.7

    class _OrchestratorProbe:
        def __init__(self) -> None:
            self.state = _StatusState()
            self.status = _StatusState()
            self.current_affect = None
            self.autonomy_state = _AutonomyState()
            self.current_goal = None

    paths = SimpleNamespace(home_dir=tmp_path, brain_dir=tmp_path / "brain", data_dir=tmp_path / "data")
    paths.brain_dir.mkdir()
    paths.data_dir.mkdir()
    monkeypatch.setattr(volition_module.config, "paths", paths)

    async def idle_ticks(engine: VolitionEngine) -> int:
        long_ago = time.monotonic() - 120.0
        engine.last_action_time = long_ago
        engine.last_activity_time = long_ago
        made = 0
        for _ in range(12):
            if await engine.tick(current_goal=None):
                made += 1
        return made

    assert await idle_ticks(VolitionEngine(_OrchestratorProbe())) == 0

    (paths.brain_dir / "phase").mkdir()
    (paths.brain_dir / "phase" / "task.md").write_text("- [ ] Write the release notes\n", encoding="utf-8")
    assert await idle_ticks(VolitionEngine(_OrchestratorProbe())) >= 1
