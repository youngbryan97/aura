"""What the backward arrow reads is her model's own state at the first steered layer, before its injection: free of the
echo of what steering put in (core/consciousness/latent_bridge.py, core/consciousness/affective_steering.py).

Review of 29 November 2026 (Bryan's reciprocal-fusion review): the readout was taken after each steered layer's
injection, and projected the stream onto the very directions the injection pushes along. With her fitted basis the
injection sets the stream's component along that direction to the push's length, so the substrate read its own push
back as her model's state.
"""
from __future__ import annotations

import time

import numpy as np
import pytest

pytestmark = pytest.mark.unit


class _Block:
    """Passes the stream through, as an identity block does."""

    def __call__(self, h, *args, **kwargs):
        return h


def _steered(alpha: float):
    from core.consciousness.affective_steering import AffectiveSteeringHook, SteeringVector

    v = np.random.default_rng(3).normal(size=64).astype(np.float32)
    v /= np.linalg.norm(v)
    vector = SteeringVector(key="frustration", layer_idx=1, d_model=64, v=v, substrate_idx=3, substrate_fn="tanh",
                            reference=0.0, spread=0.03, push=0.1)
    block = _Block()
    hook = AffectiveSteeringHook(block, 1, {"frustration": vector})
    hook.install()
    hook._active = True
    hook._alpha = alpha
    hook.override_composite_vector(v * 0.1)
    hook._last_substrate_sync_monotonic = time.monotonic()
    return block, hook, vector


def _read(alpha: float, *, on_the_tap: bool) -> float:
    mx = pytest.importorskip("mlx.core")
    from core.consciousness.latent_bridge import LatentReadoutHook

    block, steering, vector = _steered(alpha)
    readout = LatentReadoutHook(block, 1, {"frustration": vector})
    if on_the_tap:
        readout.tap_on(steering)
    else:
        # As it was read: a block wrapped after the steering hook, seeing the stream with the push in it.
        readout.install()
        readout.first_of = (readout,)
    rng = np.random.default_rng(7)
    for _ in range(5):
        block(mx.array(rng.normal(size=(1, 3, 64)).astype(np.float32)))
    return readout.get_current_readouts()["frustration"]


def test_read_on_the_tap_her_state_is_the_same_whatever_steering_put_in() -> None:
    assert _read(0.5, on_the_tap=True) == pytest.approx(_read(0.0, on_the_tap=True), abs=1e-6)


def test_read_after_the_injection_steering_s_push_came_back_as_her_state() -> None:
    assert abs(_read(0.5, on_the_tap=False) - _read(0.0, on_the_tap=False)) > 1e-3


def test_the_bridge_reads_the_first_steered_layer_on_its_tap_and_wraps_no_block() -> None:
    from types import SimpleNamespace

    from core.consciousness.latent_bridge import LatentBridge

    _block, first, vector = _steered(0.5)
    _other_block, later, _ = _steered(0.5)
    first._layer_idx, later._layer_idx = 1, 2
    library = SimpleNamespace(vectors={"frustration": vector}, get_vectors_for_layer=lambda idx: {"frustration": vector})
    engine = SimpleNamespace(_model_attached=True, _library=library, _hooks=[later, first],
                             _model_info={"target_layers": [2, 1]})
    blocks = [_Block(), _Block(), _Block()]
    kinds = [type(b) for b in blocks]
    model = SimpleNamespace(model=SimpleNamespace(layers=blocks))
    bridge = LatentBridge(engine)
    assert bridge.attach(model)
    # The first layer's tap is the bridge's; a later one's reads her model's state for what comes of what it writes
    # (core/consciousness/her_model_state.py), with what the first layer pushes along taken out.
    from core.consciousness import her_model_state

    assert first.unsteered_tap == bridge._readout_hooks[0].take
    assert later.unsteered_tap == her_model_state._RECORDER.take and her_model_state._RECORDER.taken_out == 1
    assert [type(b) for b in blocks] == kinds
    assert [h._layer_idx for h in bridge._readout_hooks] == [1]


def _drained(monkeypatch, coupling: str | None):
    import asyncio
    import multiprocessing as mp

    from core.brain.llm.mlx_client import MLXLocalClient
    from core.consciousness.latent_readout_channel import create_channel, publish_deltas
    from core.consciousness.liquid_substrate import LiquidSubstrate
    from core.runtime.service_registry import register_runtime_service

    if coupling is None:
        monkeypatch.delenv("AURA_BACKWARD_COUPLING", raising=False)
    else:
        monkeypatch.setenv("AURA_BACKWARD_COUPLING", coupling)

    async def run():
        substrate = LiquidSubstrate()
        register_runtime_service("conscious_substrate", substrate)
        client = object.__new__(MLXLocalClient)
        client._latent_readout_mem = create_channel(mp.get_context("spawn"))
        client._latent_readout_seen = None
        await client._drain_latent_readouts()
        before = np.array(substrate.x[:8], dtype=float).copy()
        publish_deltas(client._latent_readout_mem, {0: 0.30, 1: -0.20, 4: 0.25})
        written = await client._drain_latent_readouts()
        return client, written, np.array(substrate.x[:8], dtype=float) - before

    return asyncio.run(asyncio.wait_for(run(), timeout=60))


def test_held_by_default_her_model_s_reading_is_kept_and_her_state_is_not_written(monkeypatch) -> None:
    """Review of 29 November 2026: a reading earns the right to change her persistent state by what it has been worth;
    none has been measured yet."""
    client, written, moved = _drained(monkeypatch, None)
    assert written == 0.0 and np.allclose(moved, 0.0)
    status = client.backward_coupling_status()
    assert status["mode"] == "held" and status["readings_drained"] == 1 and status["written"] == 0
    assert set(status["last"]) == {"0", "1", "4"}


def test_shuffled_the_same_readings_reach_other_neurons(monkeypatch) -> None:
    from core.brain.llm.mlx_latent_reasoning import _shuffled

    assert _shuffled({0: 0.3, 1: -0.2, 4: 0.25}) == {1: 0.3, 4: -0.2, 0: 0.25}
    client, written, moved = _drained(monkeypatch, "shuffled")
    assert written > 0.0 and client.backward_coupling_status()["written"] == 1


def test_held_readings_predict_a_later_revision_without_writing_it(monkeypatch):
    import asyncio
    import multiprocessing as mp

    from core.brain.llm.mlx_client import MLXLocalClient
    from core.consciousness.latent_readout_channel import create_channel, publish_deltas
    from core.consciousness.liquid_substrate import LiquidSubstrate
    from core.container import ServiceContainer

    substrate = LiquidSubstrate()
    monkeypatch.setattr(ServiceContainer, "peek", lambda name, default=None: substrate)
    monkeypatch.setenv("AURA_BACKWARD_COUPLING", "held")
    client = object.__new__(MLXLocalClient)
    client._latent_readout_mem = create_channel(mp.get_context("spawn"))

    async def run():
        await client._drain_latent_readouts()
        with substrate.sync_lock:
            substrate.x[:2] = 0.0
            substrate.mark_state_mutated_locked("test fixture")
        for _ in range(2):
            publish_deltas(client._latent_readout_mem, {0: 0.2, 1: -0.2})
            assert await client._drain_latent_readouts() == 0
        assert client.backward_coupling_status()["held_next_read_mse"] is None
        assert np.allclose(substrate.x[:2], [0.0, 0.0])
        with substrate.sync_lock:
            substrate.x[:2] = (0.02, -0.02)
            substrate.mark_state_mutated_locked("independent observation")
        publish_deltas(client._latent_readout_mem, {0: -0.3, 1: 0.3})
        await client._drain_latent_readouts()
        status = client.backward_coupling_status()
        assert status["written"] == 0 and status["held_forecasts_scored"] == 1
        error = status["held_next_read_mse"]
        assert error["aligned"] < error["unchanged"] < error["shuffled"]
        assert np.allclose(substrate.x[:2], [0.02, -0.02])

    asyncio.run(run())


def test_refused_stimulus_does_not_count_as_a_write(monkeypatch):
    from core.consciousness.liquid_substrate import LiquidSubstrate

    async def refuse(self, vector, weight):
        return False

    monkeypatch.setattr(LiquidSubstrate, "inject_stimulus", refuse)
    client, magnitude, moved = _drained(monkeypatch, "on")
    status = client.backward_coupling_status()
    assert status["written"] == 0 and status["unchanged_or_refused"] == 1
    assert magnitude == 0 and np.allclose(moved, 0.0)
