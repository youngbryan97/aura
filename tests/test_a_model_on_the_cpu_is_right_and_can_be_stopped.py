"""On the CPU a packed model is worked out in float32 and read in steps a cancel can end (core/brain/llm/a_model_on_the_cpu.py)."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from core.brain.llm import a_model_on_the_cpu as cpu  # noqa: E402


class _Small(nn.Module):
    """Packed as hers is: four bits, its scales in bfloat16."""

    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(64, 256)
        self.layer = nn.QuantizedLinear.from_linear(nn.Linear(256, 256, bias=False), group_size=64, bits=4)
        self.set_dtype(mx.bfloat16)

    def __call__(self, tokens):
        return self.layer(self.embedding(tokens))


@pytest.fixture
def on_the_cpu(monkeypatch):
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    model = _Small()
    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(load=lambda path, **how: (model, how)))
    monkeypatch.setattr(cpu, "_step", None)
    yield model
    mx.set_default_device(before)


def _away_from_the_unpacked_weights(model) -> float:
    layer, x = model.layer, mx.random.normal((1, 5, 256), key=mx.random.key(3))
    weights = mx.dequantize(layer.weight, layer.scales.astype(mx.float32), layer.biases.astype(mx.float32), group_size=64, bits=4)
    right = x @ weights.T
    got = layer(x.astype(layer.scales.dtype)).astype(mx.float32)
    return float(mx.sqrt(((got - right) ** 2).mean()) / mx.sqrt((right ** 2).mean()))


def test_the_answer_is_the_one_its_weights_give(on_the_cpu):
    model, how = cpu.load_for_this_device("a path", adapter_path="an adapter")
    assert how == {"adapter_path": "an adapter"}
    assert model.layer.scales.dtype == mx.float32 and model.layer.weight.dtype == mx.uint32
    assert _away_from_the_unpacked_weights(model) < 1e-4


def test_a_step_is_what_is_read_in_the_time_a_cancel_may_wait(on_the_cpu, monkeypatch):
    now = iter([0.0, 9.0, 20.0, 21.0])
    monkeypatch.setattr(cpu, "time", SimpleNamespace(perf_counter=lambda: next(now)))
    cpu.load_for_this_device("a path")
    assert cpu.reading_step(512) == 8, "four tokens in the one timed second, and two seconds a step"
    assert cpu.reading_step(3) == 3


def test_a_model_too_slow_for_one_token_in_that_time_is_read_one_at_a_time(on_the_cpu, monkeypatch):
    now = iter([0.0, 90.0, 100.0, 190.0])
    monkeypatch.setattr(cpu, "time", SimpleNamespace(perf_counter=lambda: next(now)))
    cpu.load_for_this_device("a path")
    assert cpu.reading_step(512) == 1


def test_on_the_gpu_nothing_is_changed(on_the_cpu, monkeypatch):
    monkeypatch.setattr(mx, "default_device", lambda: mx.Device(mx.gpu, 0))
    model, _how = cpu.load_for_this_device("a path")
    assert model.layer.scales.dtype == mx.bfloat16
    assert cpu.reading_step(512) == 512


def test_her_worker_loads_and_reads_this_way():
    from pathlib import Path

    source = Path(cpu.__file__).with_name("mlx_worker.py").read_text(encoding="utf-8")
    assert "import load_for_this_device as _mlx_lm_load" in source
    assert source.count("from mlx_lm import load as _mlx_lm_load") == 0
    assert "return reading_step(selected)" in source
