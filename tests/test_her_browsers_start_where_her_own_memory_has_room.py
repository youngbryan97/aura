"""A browser of hers starts where her own memory has room for it under the soft ceiling her watchdog keeps, and waits
for room where it has none (core/capabilities/phantom_browser.py).

LIVE 29 November 2026 at 08:12 four of her browsers started within twenty seconds while the host had 25 GB free: the
browser asked only the host. Her managed memory reached its soft ceiling, one browser did not close in time, and her
runaway guard recorded a critical failure that locked her out of consequential work, a practice game among it.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import core.capabilities.phantom_browser as browser

pytestmark = pytest.mark.unit


def _watchdog(managed_mb: float, soft_mb: float):
    sample = SimpleNamespace(managed_rss_mb=managed_mb)
    return SimpleNamespace(last_sample=lambda: sample, thresholds=SimpleNamespace(soft_mb=soft_mb))


def _as_registered(monkeypatch, watchdog) -> None:
    from core.container import ServiceContainer

    real = ServiceContainer.get
    monkeypatch.setattr(ServiceContainer, "get", staticmethod(
        lambda name, default=None: watchdog if name == "memory_watchdog" else real(name, default)))


def test_room_is_her_memory_and_what_her_browsers_have_held(monkeypatch) -> None:
    monkeypatch.setattr(browser, "_HELD_AS_THEY_CLOSED", {"mb": 0.0, "browsers": 0.0})
    _as_registered(monkeypatch, _watchdog(46_000.0, 46_714.0))
    # Nothing measured of a browser yet: room, as the host's own admission answers what it cannot measure.
    assert browser.room_in_her_memory()["room"]
    browser._HELD_AS_THEY_CLOSED.update({"mb": 2_400.0, "browsers": 2.0})
    refused = browser.room_in_her_memory()
    assert not refused["room"] and "soft ceiling" in refused["reason"]
    _as_registered(monkeypatch, _watchdog(40_000.0, 46_714.0))
    assert browser.room_in_her_memory()["room"]


@pytest.mark.asyncio
async def test_a_browser_waits_for_room_and_is_not_started_without_it_and_no_failure_is_recorded(monkeypatch) -> None:
    monkeypatch.setattr(browser, "_HELD_AS_THEY_CLOSED", {"mb": 1_200.0, "browsers": 1.0})
    _as_registered(monkeypatch, _watchdog(46_000.0, 46_714.0))
    monkeypatch.setattr(browser.PhantomBrowser, "LAUNCH_TIMEOUT_S", 0.05)
    recorded = []
    monkeypatch.setattr(browser, "_record_browser_degradation", lambda *a, **k: recorded.append(k))
    pb = browser.PhantomBrowser(visible=False, principal="research_pipeline")
    assert await pb._start_browser() is False
    assert pb._startup_error.startswith("no_room_in_her_memory")
    assert recorded == []
