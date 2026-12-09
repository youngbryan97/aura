"""Chat waits only while the launcher owns a progressing boot."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.runtime import boot_phases
from interface.routes import chat_foreground_lane as lane


def test_allocating_status_does_not_start_boot() -> None:
    phases = boot_phases.BootPhases()
    assert phases.snapshot().state == "starting"
    phases.note_boot_progress()
    assert not lane._boot_is_still_in_progress(phases)


def test_early_boot_waits_before_an_organ_transitions() -> None:
    phases = boot_phases.BootPhases()
    with phases.booting():
        assert phases.last_change is None
        assert lane._boot_is_still_in_progress(phases)
    assert not lane._boot_is_still_in_progress(phases)


def test_stalled_boot_releases_chat_until_progress_resumes(monkeypatch) -> None:
    phases = boot_phases.BootPhases()
    clock = SimpleNamespace(monotonic=lambda: 10.0)
    monkeypatch.setattr(boot_phases, "time", clock)
    with phases.booting():
        clock.monotonic = lambda: 10.0 + lane._BOOT_TRANSITION_STALL_S
        assert not lane._boot_is_still_in_progress(phases)
        phases.note_boot_progress()
        assert lane._boot_is_still_in_progress(phases)


def test_failed_nested_boot_releases_both_owners() -> None:
    phases = boot_phases.BootPhases()
    with pytest.raises(RuntimeError, match="boot failed"), phases.booting():
        with pytest.raises(RuntimeError, match="boot failed"), phases.booting():
            raise RuntimeError("boot failed")
        assert lane._boot_is_still_in_progress(phases)
        raise RuntimeError("boot failed")
    assert not lane._boot_is_still_in_progress(phases)


@pytest.mark.asyncio
async def test_chat_waits_for_the_gate_only_during_an_owned_boot(monkeypatch) -> None:
    phases = boot_phases.BootPhases()
    monkeypatch.setattr(boot_phases, "get_boot_phases", lambda: phases)
    gate = SimpleNamespace(ensure_foreground_ready=object())
    current = None
    waits = []

    async def wait(seconds: float) -> None:
        nonlocal current
        waits.append(seconds)
        current = gate

    monkeypatch.setattr(lane, "resolve_inference_gate", lambda: current)
    monkeypatch.setattr(lane, "asyncio", SimpleNamespace(sleep=wait))
    assert await lane._await_foreground_gate(budget_s=1.0) is None
    assert waits == []
    with phases.booting():
        assert await lane._await_foreground_gate(budget_s=1.0) is gate
    assert len(waits) == 1
