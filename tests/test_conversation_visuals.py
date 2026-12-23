"""Reply graphics retain their data; browser activity stays cosmetic and local."""
from __future__ import annotations

import asyncio
import json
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


@pytest.mark.asyncio
@pytest.mark.parametrize(("engine", "dimension"), [("chromium", 2), ("webkit", 3), ("chromium", 0), ("webkit", 0)])
async def test_plot_coordinates_are_readable_on_a_narrow_screen(engine, dimension):
    playwright = pytest.importorskip("playwright.async_api")
    static = ROOT / "interface" / "static"
    plot = {
        "title": "Transformed positions",
        "caption": "Supplied coordinates in the original units.",
        "axes": ["Horizontal", "Vertical", "Depth"][:dimension],
        "basis": "illustrative",
        "interactive": True,
        "series": [{
            "label": "West",
            "mode": "points",
            "labels": ["Before", "<After>"],
            "points": [[-123.25, 0.0625, 1][:dimension], [9200000000.25, 24.0625, -14][:dimension]],
        }],
    }
    if dimension == 0:
        from core.cognition.scale_diagram import earth_moon_diagram

        reply, _ = earth_moon_diagram("both")
    else:
        reply = "```aura-plot\n" + json.dumps(plot) + "\n```"
    async with playwright.async_playwright() as app:
        try:
            browser = await getattr(app, engine).launch()
        except playwright.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip(f"{engine} browser is unavailable")
            raise
        try:
            page = await browser.new_page(viewport={"width": 320, "height": 600})
            await page.route("**/*", lambda route: route.abort())
            await page.set_content('<main style="margin:12px"><div class="msg-content"></div></main>')
            await page.add_style_tag(path=static / "chat_reading.css")
            await page.add_style_tag(path=static / "conversation_visuals.css")
            await page.add_script_tag(path=static / "chat_reading.js")
            await page.add_script_tag(path=static / "conversation_visuals.js")
            await page.evaluate("""reply => {
                const content = document.querySelector('.msg-content');
                content.innerHTML = window.AuraChatReading.render(reply);
                window.AuraConversationVisuals.enhance(content);
            }""", reply)
            if dimension == 0:
                figures = page.locator(".conversation-plot")
                assert await figures.count() == 2
                assert await figures.first.locator(".conversation-plot-measure").all_text_contents() == [
                    "12,742 km across", "3,474.8 km across",
                ]
                assert await figures.last.locator(".conversation-plot-measure").all_text_contents() == [
                    "12,742 km across", "3,474.8 km across", "376,291.6 km",
                ]
                circles = figures.last.locator(".conversation-plot-series circle")
                assert await circles.count() == 2
                assert await circles.first.is_visible()
                assert await circles.last.is_visible()
                earth_radius = float(await circles.first.get_attribute("r"))
                moon_radius = float(await circles.last.get_attribute("r"))
                centers = [float(await circles.nth(index).get_attribute("cx")) for index in range(2)]
                assert moon_radius / earth_radius == pytest.approx(1737.4 / 6371)
                assert (centers[1] - centers[0]) / earth_radius == pytest.approx(384400 / 6371)
                assert await page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                return
            labels = page.locator(".conversation-plot svg text")
            assert await labels.count() == (12 if dimension == 2 else 3)
            assert await labels.evaluate_all("""labels => labels.every(label => {
                const plot = label.ownerSVGElement.getBoundingClientRect();
                const bounds = label.getBoundingClientRect();
                return bounds.width > 0 && bounds.left >= plot.left && bounds.right <= plot.right
                    && bounds.top >= plot.top && bounds.bottom <= plot.bottom;
            })""")
            assert await page.locator(".conversation-plot-data").count() == 0
            await page.get_by_text("View coordinates", exact=True).click()
            data = page.get_by_role("region", name="Plot coordinates")
            await data.wait_for()
            assert await data.get_by_role("columnheader").all_text_contents() == [
                "Series", "Point", *plot["axes"],
            ]
            second = data.get_by_role("row").last
            assert await second.get_by_role("rowheader").inner_text() == "<After>"
            assert await second.get_by_role("cell").all_text_contents() == [
                "West", *map(str, plot["series"][0]["points"][1]),
            ]
            assert await page.evaluate("document.documentElement.scrollWidth <= innerWidth")

            sample = page.get_by_role("slider", name="Inspect point")
            await sample.focus()
            await page.keyboard.press("End")
            assert "Horizontal 9200000000.25" in await page.locator(".conversation-plot-reading").inner_text()
            await page.get_by_text("View plot specification", exact=True).click()
            assert "9200000000.25" in await page.locator(".conversation-visual-source pre").inner_text()
        finally:
            await browser.close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
@pytest.mark.asyncio
async def test_chat_visuals_respond_to_a_narrow_pane_inside_a_wide_window(engine):
    playwright = pytest.importorskip("playwright.async_api")
    static = ROOT / "interface" / "static"
    async with playwright.async_playwright() as driver:
        try:
            browser = await getattr(driver, engine).launch()
        except playwright.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip(f"{engine} browser is unavailable")
            raise
        try:
            page = await browser.new_page(viewport={"width": 1200, "height": 800})
            await page.route("**/*", lambda route: route.abort())
            await page.set_content('<main style="width:280px" class="message-reading"></main>')
            await page.add_style_tag(path=static / "chat_reading.css")
            await page.add_style_tag(path=static / "conversation_visuals.css")
            await page.add_script_tag(path=static / "chat_reading.js")
            await page.add_script_tag(path=static / "conversation_visuals.js")
            reply = "\n".join([
                "| Stage | Stored |", "| --- | --- |",
                "| Extract candidate observations | 12,000,123,700 KB |",
                "| Finish | 15,000,123,700 KB |", "",
                "```mermaid", "flowchart LR", "A[Observe] --> B[Act] --> C[Check]", "```",
            ])
            await page.evaluate("""reply => {
                const content = document.querySelector('main');
                content.innerHTML = window.AuraChatReading.render(reply);
                window.AuraConversationVisuals.enhance(content);
            }""", reply)
            assert await page.locator(".conversation-chart-row").evaluate_all(
                "(rows) => rows.every(row => row.scrollWidth <= row.clientWidth + 1)"
            )
            diagram = page.locator(".conversation-flow svg")
            await diagram.wait_for()
            assert await diagram.get_attribute("viewBox") == "0 0 248 384"
            details = page.locator(".conversation-flow details")
            await details.locator("summary").click()
            await page.locator("main").evaluate("(pane) => pane.style.width = '940px'")
            await page.wait_for_function(
                "document.querySelector('.conversation-flow svg').getAttribute('viewBox') === '0 0 712 120'"
            )
            assert await details.evaluate("(view) => view.open")
            await page.locator("main").evaluate("(pane) => pane.style.width = '700px'")
            await page.evaluate("""() => document.addEventListener('keydown',
                event => window.AuraChatReading.scrollRegion(event))""")
            diagram_region = page.get_by_role("region", name="Diagram")
            await diagram_region.focus()
            await page.keyboard.press("ArrowRight")
            assert await diagram_region.evaluate("(region) => region.scrollLeft") == 40
            await page.locator("main").evaluate("(pane) => pane.style.width = '280px'")
            await page.wait_for_function(
                "document.querySelector('.conversation-flow svg').getAttribute('viewBox') === '0 0 248 384'"
            )
        finally:
            await browser.close()
