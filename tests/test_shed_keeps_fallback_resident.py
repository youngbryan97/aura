"""Regression: the foreground-protection shed must NOT unload the small
fallback models when memory is abundant.

Lived 2026-07-15 soak: with the router routing AROUND a not-ready cortex,
shedding the 7B/1.5B fallbacks left nothing resident to answer — every
warming-cortex turn cascaded to a no-reply death spiral (7B >56s, 1.5B
>14.7s thrashing to reload) despite 42GB free. The small models are the
guaranteed fast-answer path; only genuine memory pressure may shed them.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import core.brain.inference_gate as ig

pytestmark = pytest.mark.unit


class _FakeClient:
    def __init__(self):
        self.rebooted = False

    def is_alive(self):
        return not self.rebooted

    async def reboot_worker(self, reason="", mark_failed=False):
        self.rebooted = True


@pytest.mark.asyncio
async def test_shed_skips_when_memory_is_abundant(monkeypatch):
    gate = ig.InferenceGate.__new__(ig.InferenceGate)
    gate._last_background_memory_shed_at = 0.0
    gate._mlx_client = object()

    fake = _FakeClient()
    monkeypatch.setattr("core.brain.llm.mlx_client._CLIENTS", {"/m/qwen-7b": fake}, raising=False)
    # 50GB free — far above the 24GB cortex + 8GB fallback reserve.
    monkeypatch.setattr(
        "core.utils.memory_monitor.get_memory_pressure_snapshot",
        lambda *a, **k: pressure_snapshot(50.0),
    )

    await gate._shed_background_workers_for_memory_pressure(force=True)
    assert fake.rebooted is False, "fallback worker must stay resident with 50GB free"


@pytest.mark.asyncio
async def test_shed_proceeds_under_real_pressure(monkeypatch):
    gate = ig.InferenceGate.__new__(ig.InferenceGate)
    gate._last_background_memory_shed_at = 0.0
    gate._mlx_client = object()

    fake = _FakeClient()
    monkeypatch.setattr("core.brain.llm.mlx_client._CLIENTS", {"/m/qwen-7b": fake}, raising=False)
    # 10GB free — below the cortex requirement; shedding is correct.
    monkeypatch.setattr(
        "core.utils.memory_monitor.get_memory_pressure_snapshot",
        lambda *a, **k: pressure_snapshot(10.0),
    )

    await gate._shed_background_workers_for_memory_pressure(force=True)
    assert fake.rebooted is True, "fallback worker must be shed under real pressure"


def pressure_snapshot(available_gb, *, blocked=False):
    return SimpleNamespace(
        total_gb=64.0,
        pressure_pct=70.0,
        available_gb=available_gb,
        observation_available=True,
        refuse_heavy_local_generation=blocked,
    )


@pytest.mark.asyncio
async def test_resident_cortex_reclaims_process_headroom_before_sacrificing_fallback(monkeypatch):
    gate = ig.InferenceGate.__new__(ig.InferenceGate)
    gate._last_background_memory_shed_at = 0.0
    primary = _FakeClient()
    fallback = _FakeClient()
    optional = _FakeClient()
    gate._mlx_client = primary
    gate._brainstem_client = fallback
    fallback.model_path = "/m/fallback"
    monkeypatch.setattr(
        "core.brain.llm.mlx_client.clients_snapshot",
        lambda: {fallback.model_path: fallback, "/m/optional": optional, "/m/primary": primary},
    )
    sample_refreshes = []

    def observe(*, force_refresh=False):
        sample_refreshes.append(force_refresh)
        return pressure_snapshot(19.0, blocked=not optional.rebooted)

    monkeypatch.setattr("core.utils.memory_monitor.get_memory_pressure_snapshot", observe)

    assert gate._background_memory_pressure_active()
    await gate._shed_background_workers_for_memory_pressure(reason="protected_foreground_shed")

    assert optional.rebooted
    assert not fallback.rebooted
    assert not primary.rebooted
    assert sample_refreshes == [False, False, True]
    assert gate.last_shed_receipt()["shed"] == 1


@pytest.mark.asyncio
async def test_unload_fences_request_lane_until_reboot_finishes(monkeypatch):
    from core.brain.llm.mlx_client import MLXLocalClient

    client = MLXLocalClient(model_path="/m/idle-unload-test")
    monkeypatch.setattr(client, "is_alive", lambda: True)
    process = object()
    monkeypatch.setattr(client, "_process", process)
    released = []

    async def reboot(*, reason, mark_failed, expected_process):
        assert expected_process is process
        assert not client._try_acquire_request_lock(owner_label="new request")
        released.append(reason)
        return True

    monkeypatch.setattr(client, "reboot_worker", reboot)
    assert client._try_acquire_request_lock(owner_label="existing request")
    try:
        assert not await client.unload_idle_worker("memory_pressure")
        assert released == []
    finally:
        client._release_request_lock()

    assert not await client.unload_idle_worker("memory_pressure", expected_process=object())
    assert await client.unload_idle_worker("memory_pressure", expected_process=process)
    assert released == ["memory_pressure"]
    assert not client._request_lock.locked()
