"""A background model let go because her own memory held all her optional work back is not loaded again while loading
it would put her back past that line (core/brain/llm/models_let_go_when_idle.what_loading_it_would_hold_back).

LIVE 14 December 2026, from 23:17 to 23:42, her background lane was let go five times and loaded again 132, 17, 35,
34 and 48 s later, and her practice waited on her own ceiling the whole time. No model is loaded here, and no worker is started.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from core.brain.llm import how_big_is_the_checkpoint, models_let_go_when_idle
from core.brain.llm_health_router import BRAINSTEM_ENDPOINT, EndpointHealth, HealthAwareLLMRouter
from core.organism import welfare as welfare_mod
from core.resilience import memory_watchdog as mw

pytestmark = pytest.mark.unit

SOFT_MB = 46_714.0
LETHAL_MB = 57_180.0
MODEL = "/models/a-background-model"
PROJECTED_GB = 11.0


@pytest.fixture
def her(monkeypatch):
    """Her tree as the watchdog last read it, and a welfare model that reads it afresh."""
    held = SimpleNamespace(mb=30_000.0)

    def watchdog():
        sample = mw.MemorySample(core_rss_mb=held.mb * 0.2, child_rss_mb=held.mb * 0.8, swap_used_gb=0.0,
                                 system_percent=60.0, total_ram_gb=64.0, sampled_at=0.0, footprint_mb=held.mb)
        return SimpleNamespace(last_sample=sample, thresholds=SimpleNamespace(soft_mb=SOFT_MB, lethal_mb=LETHAL_MB))

    monkeypatch.setattr(mw, "get_memory_watchdog", watchdog)
    monkeypatch.setattr(welfare_mod, "_MODEL_SINGLETON", welfare_mod.WelfareModel())
    monkeypatch.setattr(how_big_is_the_checkpoint, "_projected_model_footprint_gb", lambda _path: PROJECTED_GB)
    monkeypatch.setattr(models_let_go_when_idle, "_HELD_MB", {})
    return held


def test_a_model_that_fits_under_her_line_may_be_loaded(her):
    her.mb = SOFT_MB - 1024.0 * PROJECTED_GB - 500.0
    assert models_let_go_when_idle.what_loading_it_would_hold_back(MODEL) == ""


def test_a_model_that_would_put_her_past_her_line_is_not_loaded(her):
    her.mb = SOFT_MB - 1024.0 * PROJECTED_GB + 500.0
    assert welfare_mod.welfare_block_reason() == ""
    assert models_let_go_when_idle.what_loading_it_would_hold_back(MODEL).startswith("welfare_memory_integrity_")


def test_what_it_held_when_let_go_counts_where_it_is_more_than_its_projection(her):
    her.mb = SOFT_MB - 1024.0 * PROJECTED_GB - 500.0
    models_let_go_when_idle.held_when_let_go(MODEL, int((1024.0 * PROJECTED_GB + 1000.0) * 1024 * 1024))
    assert models_let_go_when_idle.what_loading_it_would_hold_back(MODEL) != ""
    # Another model's measure is its own.
    assert models_let_go_when_idle.what_loading_it_would_hold_back("/models/another") == ""


def test_less_held_when_let_go_than_projected_leaves_the_projection_standing(her):
    her.mb = SOFT_MB - 1024.0 * PROJECTED_GB + 500.0
    models_let_go_when_idle.held_when_let_go(MODEL, 1024 * 1024 * 1024)
    assert models_let_go_when_idle.what_loading_it_would_hold_back(MODEL) != ""


@dataclass
class _Snap:
    pressure_pct: float = 40.0
    available_gb: float = 40.0
    process_rss_gb: float = 20.0
    process_rss_limit_gb: float = 57.0


def _admission(monkeypatch) -> str | None:
    monkeypatch.setenv("AURA_DESKTOP_RESOURCE_GUARD", "1")
    monkeypatch.delenv("AURA_BACKGROUND_BRAINSTEM_MAX_PRESSURE_PCT", raising=False)
    monkeypatch.delenv("AURA_BACKGROUND_BRAINSTEM_MIN_AVAILABLE_GB", raising=False)
    monkeypatch.setattr("core.utils.memory_monitor.get_memory_pressure_snapshot", lambda: _Snap())
    monkeypatch.setattr("core.utils.memory_monitor.kernel_memory_pressure_level", lambda: "normal")
    monkeypatch.setattr("core.brain.llm_background_deferral._floor_for_the_model_on_this_lane", lambda: 0.0)
    endpoint = EndpointHealth(name=BRAINSTEM_ENDPOINT, url="local://brainstem", model="a background model")
    return HealthAwareLLMRouter._desktop_background_endpoint_deferral_reason(endpoint)


def test_the_background_lane_is_not_admitted_where_it_would_put_her_past_her_line(her, monkeypatch):
    her.mb = SOFT_MB - 1024.0 * PROJECTED_GB + 500.0
    reason = _admission(monkeypatch)
    assert reason is not None and reason.startswith(f"desktop_background_her_own_line:{BRAINSTEM_ENDPOINT}:welfare_")


def test_the_background_lane_is_admitted_where_the_machine_and_her_line_both_have_room(her, monkeypatch):
    her.mb = SOFT_MB - 1024.0 * PROJECTED_GB - 500.0
    assert _admission(monkeypatch) is None


class _Allostasis:
    """Her allostasis as the admission asks it: whether it holds heavy work back, and her tree's last reading."""

    def __init__(self, *, holds: bool = False, tree_mb: float | None = 30_000.0, amber_mb: float = 36_880.0) -> None:
        self.holds, self.tree_mb, self.amber_mb = holds, tree_mb, amber_mb

    def should_defer_heavy_work(self) -> tuple[bool, str]:
        return (True, "allostasis conserving: red-line crossing forecast in 15min") if self.holds else (False, "allostasis nominal")

    def reading_of(self, key: str) -> tuple[float, float] | None:
        assert key == "process_tree_footprint_mb"
        return None if self.tree_mb is None else (self.tree_mb, self.amber_mb)


@pytest.fixture
def allostasis(monkeypatch):
    from core.container import ServiceContainer

    held = _Allostasis()
    real = ServiceContainer.get
    monkeypatch.setattr(ServiceContainer, "get",
                        classmethod(lambda cls, name, default=None: held if name == "allostasis_engine"
                                    else real(name, default=default)))
    return held


def test_nothing_is_loaded_for_background_work_while_her_allostasis_holds_her_heavy_work_back(her, allostasis):
    her.mb, allostasis.tree_mb = 20_000.0, 20_000.0
    allostasis.holds = True
    assert models_let_go_when_idle.what_loading_it_would_hold_back(MODEL) == "allostasis_conserving"


def test_a_model_that_would_take_her_tree_past_where_her_allostasis_begins_to_foretell_is_not_loaded(her, allostasis):
    # LIVE 15 December 2026: 33 GB of her tree and 11 of the model, against a line at 36.9 GB.
    her.mb = allostasis.tree_mb = 33_000.0
    reason = models_let_go_when_idle.what_loading_it_would_hold_back(MODEL)
    assert reason.startswith("allostasis_process_tree_footprint_mb_") and "past_36.0GB" in reason


def test_a_model_with_room_under_both_lines_may_be_loaded(her, allostasis):
    her.mb = allostasis.tree_mb = 36_880.0 - 1024.0 * PROJECTED_GB - 500.0
    assert models_let_go_when_idle.what_loading_it_would_hold_back(MODEL) == ""
    allostasis.tree_mb = None
    assert models_let_go_when_idle.what_loading_it_would_hold_back(MODEL) == ""


def test_the_background_lane_is_not_admitted_while_her_allostasis_holds_her_back(her, allostasis, monkeypatch):
    her.mb = allostasis.tree_mb = 20_000.0
    allostasis.holds = True
    reason = _admission(monkeypatch)
    assert reason == f"desktop_background_her_own_line:{BRAINSTEM_ENDPOINT}:allostasis_conserving"


def test_her_allostasis_says_its_last_fresh_reading_and_amber_line(tmp_path):
    from core.autonomic.allostasis import AllostasisEngine

    clock = {"t": 1_000.0}
    engine = AllostasisEngine(data_dir=tmp_path, now_fn=lambda: clock["t"])
    assert engine.reading_of("process_tree_footprint_mb") is None
    engine.ingest({"process_tree_footprint_mb": 33_000.0}, at=clock["t"])
    now, amber = engine.reading_of("process_tree_footprint_mb")
    assert now == 33_000.0 and amber == engine.status()["vitals"]["process_tree_footprint_mb"]["amber"]
    assert engine.reading_of("no such vital") is None
    clock["t"] += 24 * 3600.0
    assert engine.reading_of("process_tree_footprint_mb") is None
