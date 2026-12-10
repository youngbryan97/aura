"""Where this context read untrusted content, the front window is read by the resident bridge straight away.

The provenance policy refuses AppleScript from a context that read untrusted content. Her ambient loop asked it first on
every tick anyway: LIVE 8 December 2026, 3,228 refusals in one day's log, each followed by the bridge, which answered.
The check asked first is the gateway's own, and it fails closed as the gateway does.
"""
from __future__ import annotations

import pytest

from core.capabilities.host_automation import AppleScriptRunner, AutomationReceipt, HostAutomationProvider
from core.security.content_provenance import ProvenanceClass, record_ingest, turn_scope


def _bridge(command, **kwargs):
    assert command == "frontmost_window_context" and kwargs["read_only"] is True
    return {"ok": True, "bridge_transport": "resident_ipc", "app": "Finder", "title": "Desktop"}


@pytest.mark.asyncio
async def test_a_context_that_read_a_web_page_asks_the_bridge_and_not_applescript(monkeypatch, caplog):
    async def never(*_args, **_kwargs):
        raise AssertionError("AppleScript was asked where the policy refuses it")

    monkeypatch.setattr(AppleScriptRunner, "run", never)
    monkeypatch.setattr("core.security.native_desktop_bridge.invoke_native_desktop_bridge", _bridge)
    with turn_scope():
        record_ingest(ProvenanceClass.WEB, "fetched a page")
        receipt = await HostAutomationProvider().get_frontmost_window_context()

    assert receipt.success and receipt.adapter == "resident_native_bridge"
    assert receipt.result == "Finder|Desktop"
    assert "Desktop provenance policy denied" not in caplog.text


@pytest.mark.asyncio
async def test_a_clean_context_still_asks_applescript_first(monkeypatch):
    asked = []

    async def run(script, **kwargs):
        asked.append(kwargs["source"])
        return AutomationReceipt(action="x", target="", adapter="applescript", success=True, result="Finder|Desktop")

    monkeypatch.setattr(AppleScriptRunner, "run", run)
    with turn_scope():
        receipt = await HostAutomationProvider().get_frontmost_window_context()

    assert asked == ["host_automation.frontmost_window_context"]
    assert receipt.adapter == "applescript" and receipt.result == "Finder|Desktop"


def test_the_check_answers_as_the_gateway_refuses():
    from core.runtime.desktop_action_gateway import _refuse_if_untrusted_context, refused_in_this_context

    with turn_scope():
        assert refused_in_this_context() is False
        assert _refuse_if_untrusted_context("run_applescript", "unit") is None
        record_ingest(ProvenanceClass.WEB, "fetched a page")
        assert refused_in_this_context() is True
        assert _refuse_if_untrusted_context("run_applescript", "unit")["refused"] == "untrusted_context"


def test_a_check_that_cannot_be_made_refuses(monkeypatch):
    import core.security.rule_of_two as rule_of_two
    from core.runtime.desktop_action_gateway import refused_in_this_context

    def broken():
        raise RuntimeError("the registry is down")

    monkeypatch.setattr(rule_of_two, "get_rule_of_two_registry", broken)
    assert refused_in_this_context() is True


@pytest.mark.asyncio
async def test_pursuit_window_bounds_do_not_attempt_script_when_provenance_refuses(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from core.capabilities import host_automation, window_server
    from core.runtime import desktop_action_gateway
    from core.skills.screen_pursuit_surface import window_bounds

    provider = host_automation.HostAutomationProvider()
    inspect = AsyncMock(return_value=SimpleNamespace(success=True, result="-200, 20, 900, 700"))
    monkeypatch.setattr(provider, "inspect_applescript", inspect)
    monkeypatch.setattr(host_automation, "get_host_automation", lambda: provider)
    monkeypatch.setattr(window_server, "windows", lambda **_kwargs: ())
    monkeypatch.setattr(desktop_action_gateway, "refused_in_this_context", lambda: True)
    assert await window_bounds("Example Board") is None
    inspect.assert_not_called()

    monkeypatch.setattr(desktop_action_gateway, "refused_in_this_context", lambda: False)
    assert await window_bounds("Example Board") == (-200, 20, 900, 700)
    assert inspect.await_args.kwargs["source"] == "screen_pursuit.window_bounds"


@pytest.mark.asyncio
async def test_browser_observations_check_provenance_before_authorization_or_script(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from core.capabilities.browser_controller import BrowserController
    from core.runtime import desktop_action_gateway

    browser = BrowserController()
    browser._preferred_browser = "Google Chrome"
    authorize = AsyncMock(return_value=SimpleNamespace(approved=True))
    read = AsyncMock(return_value=AutomationReceipt(
        action="get_open_tabs", target="Chrome", adapter="applescript",
        success=True, result="https://example.com/|Example",
    ))
    monkeypatch.setattr(browser, "_authorize_effect", authorize)
    monkeypatch.setattr(AppleScriptRunner, "run", read)
    monkeypatch.setattr(desktop_action_gateway, "refused_in_this_context", lambda: True)
    assert await browser.get_open_tabs() == []
    assert not (await browser.current_page())["url"]
    authorize.assert_not_called()
    read.assert_not_called()

    monkeypatch.setattr(desktop_action_gateway, "refused_in_this_context", lambda: False)
    assert await browser.get_open_tabs() == [{"url": "https://example.com/", "title": "Example"}]
    assert authorize.await_args.kwargs["read_only"] is True
    assert read.await_args.kwargs["source"] == "browser_controller.get_open_tabs"
    assert read.await_args.kwargs["read_only"] is True
