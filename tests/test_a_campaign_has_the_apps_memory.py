"""A run of her whole self is given the memory the app gives her, so that what lets a model in and what stops it agree.

29 December 2026: a campaign let her models in up to 46.1 GB and stopped her at 35.8. Her brainstem came in beside her
cortex, her cortex was stopped in the middle of an answer, and it was refused twenty times when it tried to come back.
"""

from __future__ import annotations

import pytest

from core.brain import lane_admission
from core.runtime import desktop_boot_safety
from tools import whole_environment

_GB = 1024**3


#: What the child process works out, as it is written in tools/whole_environment.py, and the same thing asked for here.
_WRITTEN = {
    "AURA_PROCESS_RSS_LIMIT_GB": ("str(round(b.compute_process_rss_limit(memory, app) / 2**30, 3))", "compute_process_rss_limit"),
    "AURA_METAL_CACHE_CAP_GB": ("str(round(b.compute_mlx_cache_limit(memory, app) / 2**30, 3))", "compute_mlx_cache_limit"),
}


def _pinned(name: str, total_gb: int) -> float:
    written, rule = _WRITTEN[name]
    assert whole_environment._MEMORY[name] == written
    return round(getattr(desktop_boot_safety, rule)(total_gb * _GB, {"AURA_DESKTOP_RESOURCE_GUARD": "1"}) / _GB, 3)


@pytest.fixture
def outside_the_app(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in (
        "AURA_DESKTOP_RESOURCE_GUARD",
        "AURA_LAUNCHED_FROM_APP",
        "AURA_SAFE_BOOT_DESKTOP",
        "AURA_PROCESS_RSS_LIMIT_GB",
        "AURA_LANE_BUDGET_GB",
        "AURA_LANE_BUDGET_FRACTION",
    ):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_the_ceiling_is_the_apps_own(outside_the_app: pytest.MonkeyPatch) -> None:
    app = desktop_boot_safety.compute_process_rss_limit(64 * _GB, {"AURA_DESKTOP_RESOURCE_GUARD": "1"}) / _GB
    assert _pinned("AURA_PROCESS_RSS_LIMIT_GB", 64) == pytest.approx(app, abs=0.001)
    assert _pinned("AURA_PROCESS_RSS_LIMIT_GB", 64) == pytest.approx(51.84, abs=0.001)


def test_what_is_let_in_is_not_stopped_for_being_there(outside_the_app: pytest.MonkeyPatch) -> None:
    let_in = lane_admission._budget_for_total_gb(64.0)
    without_the_pin = desktop_boot_safety.compute_process_rss_limit(64 * _GB, {}) / _GB
    assert without_the_pin < let_in, "the two agree by themselves now, so the pin may no longer be needed"
    assert _pinned("AURA_PROCESS_RSS_LIMIT_GB", 64) >= let_in


def test_the_monitor_goes_by_the_pinned_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    from core.utils.memory_monitor import get_memory_pressure_snapshot

    ceiling = _pinned("AURA_PROCESS_RSS_LIMIT_GB", 64)
    monkeypatch.setenv("AURA_PROCESS_RSS_LIMIT_GB", str(ceiling))
    assert get_memory_pressure_snapshot(force_refresh=True).process_rss_limit_gb == pytest.approx(ceiling)


def test_freed_buffers_are_bounded_as_in_the_app() -> None:
    cap = _pinned("AURA_METAL_CACHE_CAP_GB", 64)
    assert cap == desktop_boot_safety.METAL_CACHE_CEILING_GB
    # Outside the app the bound has a floor of 8 GB. Without the pin it was 48.
    assert desktop_boot_safety.compute_mlx_cache_limit(64 * _GB, {"AURA_METAL_CACHE_CAP_GB": str(cap)}) == 8 * _GB
    assert desktop_boot_safety.compute_mlx_cache_limit(64 * _GB, {}) == 48 * _GB


def test_the_pins_are_resolved_with_the_others() -> None:
    assert set(whole_environment._MEMORY) == set(_WRITTEN)
    assert set(whole_environment._MEMORY).isdisjoint(whole_environment._ISOLATION)
    assert "_MEMORY" in whole_environment.enter_whole_environment.__code__.co_names
