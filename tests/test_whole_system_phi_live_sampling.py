from __future__ import annotations

import asyncio
import io
import json
from types import SimpleNamespace
import urllib.request

import pytest

from core.consciousness import integrated_information
from tools import measure_whole_system_phi as sampler

pytestmark = pytest.mark.unit


def _snapshot(index, *, process_started=100):
    return {
        "runtime_revision": {"actual_commit_sha": "a" * 40},
        "resilience": {"conversation_lane": {"process_started_at": process_started}},
        "health_read_model": {"captured_at_unix": 1000 + index * 5},
        "cycle_count": 10000 + index,
        "liquid_state": {"curiosity": index / 100, "focus": 0.1},
        "qualia": {"pri": index / 200, "q_norm": 0.2, "_stale": True},
        "mhaf": {"phi": 0.6, "free_energy": 0.1 * index},
    }


@pytest.fixture
def serve(monkeypatch):
    async def no_wait(_seconds):
        pass

    def responses(snapshots):
        replies = iter(snapshots)

        def read(url, *, timeout):
            assert url == "http://127.0.0.1:8000/api/health"
            assert timeout == 3
            return io.BytesIO(json.dumps(next(replies)).encode())

        monkeypatch.setattr(urllib.request, "urlopen", read)
        monkeypatch.setattr(sampler.asyncio, "sleep", no_wait)

    return responses


def test_live_sampling_uses_distinct_snapshots_with_measured_channels(serve, monkeypatch):
    snapshots = [_snapshot(index) for index in range(17)]
    del snapshots[6]["liquid_state"]["focus"]
    serve([snapshot for snapshot in snapshots for _ in range(2)])

    def estimate(matrix, *, channel_names, n_surrogates, n_boot):
        assert channel_names == ("liquid_state.curiosity", "mhaf.free_energy")
        assert matrix.shape == (17, 2)
        assert matrix[:, 0].tolist() == [index / 100 for index in range(17)]
        assert (n_surrogates, n_boot) == (31, 29)
        return SimpleNamespace(to_dict=lambda: {"n_samples": len(matrix)})

    monkeypatch.setattr(integrated_information, "estimate_whole_system_phi", estimate)
    result = asyncio.run(sampler.run_live_api(1, 34 / 60, 8000, n_surrogates=31, n_boot=29))
    assert result["distinct_snapshots"] == 17
    assert result["polls"] == 34
    assert result["snapshot_interval_seconds"] == [5.0, 5.0]
    assert result["runtime_commit"] == "a" * 40
    assert result["campaign"]["trials_ran"] == 0


def test_live_sampling_does_not_join_different_processes(serve):
    serve([_snapshot(0), _snapshot(1, process_started=120)])
    with pytest.raises(RuntimeError, match="identity was unavailable or changed"):
        asyncio.run(sampler.run_live_api(1, 1, 8000))


def test_repeated_health_polling_cannot_fill_a_measurement_window(serve):
    serve([_snapshot(0)] * 60)
    with pytest.raises(RuntimeError, match="Only 1 distinct health snapshots"):
        asyncio.run(sampler.run_live_api(1, 1, 8000))
