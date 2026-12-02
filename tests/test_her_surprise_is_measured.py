"""Her surprise is what her world model measures. Her model says nothing of how surprised she is.

Until 30 November 2026 her mind tick also asked her model to guess what would be said next, and then how wrong it had
been. That was set against whatever was said last, her own words included, and was 0.5 where it gave no number.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.phases import affect_appraisal

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]


def _her_world(monkeypatch, *, seen: int, rank):
    model = SimpleNamespace(learned=SimpleNamespace(get_status=lambda: {"step_count": seen}), surprise_rank=lambda: rank)
    monkeypatch.setattr("core.runtime.service_registry.get_runtime_service",
                        lambda name, default=None: model if name == "unified_world_model" else default)


@pytest.mark.parametrize("rank", [0.0, 0.25, 1.0])
def test_what_her_world_model_measured_is_her_surprise(monkeypatch, rank) -> None:
    _her_world(monkeypatch, seen=12, rank=rank)
    assert affect_appraisal._world_surprise() == rank


@pytest.mark.parametrize(("seen", "rank"), [(0, 0.5), (12, None)])
def test_where_nothing_was_measured_there_is_no_surprise_and_not_half_of_one(monkeypatch, seen, rank) -> None:
    _her_world(monkeypatch, seen=seen, rank=rank)
    assert affect_appraisal._world_surprise() is None


def test_nothing_is_left_of_her_model_saying_how_surprised_she_is() -> None:
    assert importlib.util.find_spec("core.brain.predictive_engine") is None
    tick = (ROOT / "core" / "mind_tick.py").read_text(encoding="utf-8")
    assert "predictive_engine" not in tick and "surprise_signal" not in tick
    # What was said is not put in her causal world model as things that go together. Only what takes it out names it.
    assert [path.name for path in (ROOT / "core").rglob("*.py")
            if '"mind_tick.prediction_surprise"' in path.read_text(encoding="utf-8", errors="replace")] == ["causal_world_model.py"]
