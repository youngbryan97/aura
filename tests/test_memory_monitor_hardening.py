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
    assert pressure_reads[0][0] != get_ident() and pressure_reads[0][1] == {"include_process_tree": False}
