from types import SimpleNamespace

import pytest

from core.utils.memory_monitor import AppleSiliconMemoryMonitor


def test_memory_monitor_clamps_psutil_percent(monkeypatch):
    from core.runtime.resource_observation import HostResourceObserver

    monitor = AppleSiliconMemoryMonitor(observer=HostResourceObserver())
    monkeypatch.setattr(
        "core.utils.memory_monitor.psutil.virtual_memory",
        lambda: SimpleNamespace(percent=132.4),
    )

    assert monitor._get_pressure_sysctl() == 100


def test_memory_monitor_uses_available_total_when_percent_missing(monkeypatch):
    from core.runtime.resource_observation import HostResourceObserver

    monitor = AppleSiliconMemoryMonitor(observer=HostResourceObserver())
    monkeypatch.setattr(
        "core.utils.memory_monitor.psutil.virtual_memory",
        lambda: SimpleNamespace(percent=None, total=1_000, available=250),
    )

    assert monitor._get_pressure_sysctl() == 75


def test_memory_monitor_reports_an_unavailable_sample():
    observer = SimpleNamespace(
        memory=lambda **_: SimpleNamespace(
            available=False,
            error="sample failed",
        )
    )
    monitor = AppleSiliconMemoryMonitor(observer=observer)

    assert monitor._get_pressure_sysctl() is None


@pytest.mark.asyncio
async def test_unavailable_memory_does_not_enter_critical_mode(monkeypatch):
    import asyncio
    from threading import get_ident

    from core.guardians import memory_guard
    from core.runtime.resource_observation import SimulatedResourceObserver, resource_observer_scope

    observer = SimulatedResourceObserver()
    observer.configure_memory(observation_available=False)
    pressure_reads = []
    sample = observer.memory
    guard = memory_guard.MemoryGuard()

    def observed(**kwargs):
        pressure_reads.append((get_ident(), kwargs))
        return sample(**kwargs)

    async def one_pass(_):
        guard._running = False

    def unexpected_service(*args, **kwargs):
        pytest.fail("An unavailable sample reached mitigation")

    monkeypatch.setattr(observer, "memory", observed)
    monkeypatch.setattr(memory_guard, "get_runtime_service", unexpected_service)
    monkeypatch.setattr(memory_guard, "asyncio", SimpleNamespace(sleep=one_pass, to_thread=asyncio.to_thread))
    guard._running = True
    with resource_observer_scope(observer):
        await guard._watch_loop()
    assert guard.consecutive_strikes == 0
    assert len(pressure_reads) == 1
    assert pressure_reads[0][0] != get_ident()


@pytest.mark.asyncio
async def test_guard_uses_kernel_and_headroom_and_keeps_pressure_through_the_warning_band(monkeypatch):
    from dataclasses import replace

    from core.guardians import memory_guard
    from core.runtime.resource_observation import SimulatedResourceObserver
    from core.utils.memory_monitor import get_memory_pressure_snapshot

    observer = SimulatedResourceObserver()
    sample = get_memory_pressure_snapshot(observer=observer, force_refresh=True)
    sample = replace(
        sample, available_gb=12.0, min_available_gb=6.0, pressure_pct=85.0,
        warning_pct=78.0, high_pct=84.0, critical_pct=90.0,
        kernel_pressure_level="normal", observation_available=True,
    )
    mode = SimpleNamespace(high_pressure_mode=False)
    collections = []
    sheds = []

    async def shed(*, reason):
        sheds.append(reason)

    gate = SimpleNamespace(_shed_background_workers_for_memory_pressure=shed)
    services = {"llm_router": mode, "inference_gate": gate}
    monkeypatch.setattr(memory_guard, "get_runtime_service", lambda name, default=None: services.get(name, default))
    monkeypatch.setattr(memory_guard.gc, "collect", lambda *, generation: collections.append(generation))
    guard = memory_guard.MemoryGuard()
    await guard._apply_sample(sample)
    assert not mode.high_pressure_mode
    unknown_kernel = replace(sample, kernel_pressure_level="unknown")
    await guard._apply_sample(unknown_kernel)
    assert mode.high_pressure_mode
    for value in (83.9, 84.1, 79.0):
        await guard._apply_sample(replace(unknown_kernel, pressure_pct=value))
        assert mode.high_pressure_mode
    await guard._apply_sample(replace(sample, observation_available=False))
    assert mode.high_pressure_mode
    assert guard.get_status()["pressure_observed"] is False
    assert collections == [1]
    await guard._apply_sample(replace(sample, available_gb=5.0))
    assert mode.high_pressure_mode
    assert sheds == ["host_memory_guard"]
    assert collections == [1, 0]
    await guard._apply_sample(sample)
    assert not mode.high_pressure_mode
