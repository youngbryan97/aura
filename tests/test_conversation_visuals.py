"""Reply graphics retain their data; browser activity stays cosmetic and local."""
from __future__ import annotations

import asyncio
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.perception import browser_presence as presence

#: A person's own folder, wherever this runs: what they name is in it.
HOME = str(Path.home())

ROOT = Path(__file__).resolve().parents[1]


def test_numeric_and_flow_contracts():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is unavailable; the JS contract was not measured")
    result = subprocess.run([node, str(ROOT / "tests/js/conversation_visuals.mjs"), str(ROOT)],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr


def test_activity_never_exports_page_secrets():
    payload = presence.activity_payload("reading", "started", "https://name:password@example.org/private/account?secret=123#message", False)
    assert payload["url"] == "https://example.org"
    assert not list(presence.activity_keeps_page_secrets_local())
    for url in (f"file://{HOME}/private.txt", "about:blank", "https://[broken"):
        assert presence.activity_payload("reading", "completed", url, False)["url"] == ""
    with pytest.raises(ValueError):
        presence.activity_payload("run script", "started", "https://example.org", False)


class Page:
    url = "https://example.org/account?token=secret"

    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    async def evaluate(self, script, *args):
        self.calls.append((script, args))
        if self.fail:
            raise RuntimeError("page gone")
        return True


@pytest.mark.asyncio
async def test_cosmetic_failure_does_not_replace_the_browser_result(monkeypatch):
    from core.event_bus import get_event_bus

    async def unavailable(*_args):
        raise RuntimeError("transport gone")

    monkeypatch.setattr(get_event_bus(), "publish", unavailable)
    page = Page(fail=True)
    await presence.show_activity(SimpleNamespace(page=page, visible=False, _presence_available=True), "reading")


@pytest.mark.asyncio
async def test_capture_restores_the_mark_even_when_the_picture_fails():
    page = Page()
    presence._VISIBLE_UNTIL[page] = time.monotonic() + 5
    with pytest.raises(RuntimeError, match="capture failed"):
        async with presence.without_presence(page):
            raise RuntimeError("capture failed")
    assert "suspend" in page.calls[0][0] and "resume" in page.calls[1][0]


@pytest.mark.asyncio
async def test_an_expired_mark_costs_no_browser_round_trips():
    page = Page()
    async with presence.without_presence(page):
        await asyncio.sleep(0)
    assert not page.calls


def test_changed_source_has_no_current_measurement(tmp_path):
    import hashlib
    import json

    from core.organism.model_validation_presentation import CHECKS, SOURCES, measured_presentation
    from core.organism.nothing_measured import NothingMeasured

    with pytest.raises(NothingMeasured):
        measured_presentation(tmp_path)
    sources = {}
    for relative in SOURCES:
        source = tmp_path / relative
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("measured source")
        sources[relative] = hashlib.sha256(source.read_bytes()).hexdigest()
    receipt = tmp_path / "docs/evidence/conversation-presence-2026-10-21.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps({"schema": "aura.presentation.browser_measurement.v1",
                                   "ok": True, "sources": sources, "checks": sorted(CHECKS)}))
    assert measured_presentation(tmp_path) is True
    (tmp_path / SOURCES[0]).write_text("unmeasured change")
    with pytest.raises(NothingMeasured):
        measured_presentation(tmp_path)


@pytest.mark.asyncio
async def test_a_delayed_overlay_acknowledgement_does_not_taint_an_action_or_skip_capture_suspension(monkeypatch):
    from core.event_bus import get_event_bus

    async def publish(*args):
        return None

    class DelayedAcknowledgement(Page):
        async def evaluate(self, script, *args):
            self.calls.append((script, args))
            if "?.show" in script:
                raise TimeoutError
            return True

    faults = []
    monkeypatch.setattr(get_event_bus(), "publish", publish)
    monkeypatch.setattr(presence, "record_degradation", lambda *args, **kwargs: faults.append(args))
    page = DelayedAcknowledgement()
    browser = SimpleNamespace(page=page, visible=True, _presence_available=True)

    await presence.show_activity(browser, "reading")
    async with presence.without_presence(page):
        assert "suspend" in page.calls[-1][0]

    assert "resume" in page.calls[-1][0]
    assert faults == []


@pytest.mark.asyncio
async def test_capture_releases_its_overlay_suspension_after_losing_the_acknowledgement():
    class LostAcknowledgement(Page):
        active = set()

        async def evaluate(self, script, args):
            if "?.suspend" in script:
                self.active.add(args["id"])
                raise TimeoutError
            if "?.resume" in script:
                self.active.discard(args)

    page = LostAcknowledgement()
    presence._VISIBLE_UNTIL[page] = time.monotonic() + 5
    async with presence.without_presence(page):
        first, = page.active
        async with presence.without_presence(page):
            assert len(page.active) == 2
        assert page.active == {first}
    assert not page.active
