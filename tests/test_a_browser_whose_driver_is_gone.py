"""A browser whose driver is gone is left, not raised over what the work met first (LIVE 12 December 2026)."""

from __future__ import annotations

import asyncio

import pytest

from core.runtime.errors import get_degradation_tracker

playwright = pytest.importorskip("playwright.async_api")


class _GoneBrowser:
    async def close(self) -> None:
        raise playwright.Error("Browser.close: Connection closed while reading from the driver")


class _Browser:
    closed = False

    async def close(self) -> None:
        self.closed = True


def test_closing_a_browser_whose_driver_is_gone_is_recorded_and_does_not_raise() -> None:
    from core.understanding.carriers.building import _closed

    tracker = get_degradation_tracker()
    tracker.reset()
    asyncio.run(_closed(_GoneBrowser()))
    assert any("could not close the browser" in r.action for r in tracker.recent(subsystem="making"))
    tracker.reset()


def test_a_browser_that_can_be_closed_is_closed() -> None:
    from core.understanding.carriers.building import _closed

    browser = _Browser()
    asyncio.run(_closed(browser))
    assert browser.closed

@pytest.mark.asyncio
async def test_trial_failure_survives_browser_and_driver_disconnection(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from core.understanding.carriers.building import _a_browser

    browser = _GoneBrowser()
    launch = AsyncMock(return_value=browser)
    stop = AsyncMock(side_effect=playwright.Error("Connection closed while reading from the driver"))
    driver = SimpleNamespace(chromium=SimpleNamespace(launch=launch), stop=stop)
    monkeypatch.setattr(playwright, "async_playwright", lambda: SimpleNamespace(start=AsyncMock(return_value=driver)))
    failure = ValueError("the trial could not verify its result")
    with pytest.raises(ValueError) as captured:
        async with _a_browser() as issued:
            assert issued is browser
            raise failure
    assert captured.value is failure
    stop.assert_awaited_once()

    launch.side_effect = playwright.Error("browser launch failed")
    with pytest.raises(playwright.Error, match="browser launch failed"):
        async with _a_browser():
            pytest.fail("a failed launch issued a trial browser")
    assert stop.await_count == 2


@pytest.mark.asyncio
async def test_a_trial_retains_its_result_when_its_context_will_not_close(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from core.making import experiment_browser, trying

    stopped = asyncio.Event()

    async def wait_for_the_driver():
        try:
            await asyncio.Future()
        finally:
            stopped.set()

    monkeypatch.setattr(experiment_browser, "TRIAL_BROWSER_CLOSE_S", 0.01)
    monkeypatch.setattr(experiment_browser, "open_trial", AsyncMock())
    monkeypatch.setattr(trying, "_gone_through", AsyncMock(return_value={
        "generic": [{"name": "observed test", "ok": True}],
    }))
    context = SimpleNamespace(new_page=AsyncMock(return_value=SimpleNamespace(on=lambda *_: None)),
                              close=wait_for_the_driver)
    browser = SimpleNamespace(new_context=AsyncMock(return_value=context))

    result = await asyncio.wait_for(trying.try_page("<html></html>", tmp_path / "trial.html", browser), timeout=3)
    assert stopped.is_set()
    assert [check.verdict for check in result.generic] == [True]


@pytest.mark.asyncio
async def test_a_browser_that_cannot_open_a_context_leaves_the_trial_unmeasured(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from core.making import experiment_browser, trying

    async def never_responds(**_):
        await asyncio.Future()

    monkeypatch.setattr(experiment_browser, "TRIAL_BROWSER_IO_S", 0.01)
    browser = SimpleNamespace(new_context=never_responds)
    result = await asyncio.wait_for(trying.try_page("<html></html>", tmp_path / "trial.html", browser), timeout=3)
    assert len(result.generic) == 1
    assert result.generic[0].verdict is None
    assert result.breaks()


@pytest.mark.asyncio
async def test_unresponsive_driver_startup_closes_its_connection(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from core.making import experiment_browser
    from core.understanding.carriers.building import _a_browser

    async def never_responds():
        await asyncio.Future()

    monkeypatch.setattr(experiment_browser, "TRIAL_BROWSER_IO_S", 0.01)
    manager = SimpleNamespace(start=never_responds, __aexit__=AsyncMock())
    monkeypatch.setattr(playwright, "async_playwright", lambda: manager)
    with pytest.raises(TimeoutError):
        async with _a_browser():
            pytest.fail("a browser started without its driver")
    manager.__aexit__.assert_awaited_once_with(None, None, None)
