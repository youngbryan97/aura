from __future__ import annotations

from types import SimpleNamespace

import pytest

from interface import memory_ui


class _EmptyEpisodic:
    async def recall_recent_async(self, *, limit: int):
        return []


class _FailingHorcrux:
    def __init__(self) -> None:
        self.checked = False

    async def check_shards(self):
        self.checked = True
        raise RuntimeError("shard probe failed")


class _FailingMemoryVault:
    def __init__(self) -> None:
        self.read_attempted = False

    @property
    def memories(self):
        self.read_attempted = True
        raise RuntimeError("memory store unavailable")


@pytest.mark.asyncio
async def test_memory_ui_reports_degraded_when_horcrux_probe_fails(monkeypatch):
    horcrux = _FailingHorcrux()
    vault = SimpleNamespace(memories=[], horcrux=horcrux)
    facade = SimpleNamespace(vector=vault, episodic=_EmptyEpisodic(), setup=lambda: None)

    monkeypatch.setattr(
        memory_ui,
        "get_runtime_service",
        lambda _name, default=None: facade,
    )

    result = await memory_ui.get_vault_stats()

    assert result["status"] == "degraded"
    assert result["degraded"] is True
    assert "Horcrux shard check failed" in result["degradation_reasons"]
    assert result["horcrux"] == "UNKNOWN"
    assert horcrux.checked is True


@pytest.mark.asyncio
async def test_memory_ui_reports_degraded_when_memory_read_fails(monkeypatch):
    vault = _FailingMemoryVault()
    facade = SimpleNamespace(vector=vault, episodic=_EmptyEpisodic(), setup=lambda: None)

    monkeypatch.setattr(
        memory_ui,
        "get_runtime_service",
        lambda _name, default=None: facade,
    )

    result = await memory_ui.get_vault_stats()

    assert result["status"] == "degraded"
    assert result["degraded"] is True
    assert "Memory vault read failed" in result["degradation_reasons"]
    assert result["total_nodes"] is None
    assert vault.read_attempted is True


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["ready", "opening", "unavailable"])
async def test_memory_ui_labels_episode_fallback_without_counting_it_as_vault_data(monkeypatch, state):
    async def observed_shards():
        assert state == "ready"
        return {1: True, 2: True, 3: True, 4: False}

    class Vault:
        horcrux = SimpleNamespace(check_shards=observed_shards)

        @property
        def memories(self):
            assert state == "ready"
            return []

        def recovery_status(self):
            return {"state": state}

    class Episodes:
        async def recall_recent_async(self, *, limit):
            assert limit == 10
            return [SimpleNamespace(context="Workshop", action="Measured", outcome="12 metres",
                                    timestamp=1000, importance=0.8)]

    facade = SimpleNamespace(vector=Vault(), episodic=Episodes(), setup=lambda: None)
    monkeypatch.setattr(memory_ui, "get_runtime_service", lambda *_args, **_kwargs: facade)

    result = await memory_ui.get_vault_stats()
    assert result["vault_state"] == state and result["is_fallback"]
    assert result["recent_events"][0]["text"] == "Workshop -> Measured: 12 metres"
    assert result["recent_events"][0]["gravity"] is None
    if state == "ready":
        assert result["status"] == "online"
        assert result["total_nodes"] == 0
        assert result["shards_active"] == 3
    else:
        assert result["status"] == "degraded"
        assert result["horcrux"] == "UNAVAILABLE"
        for metric in ("total_nodes", "total_mass_kb", "evaporation_count", "bit_density", "shards_active"):
            assert result[metric] is None
