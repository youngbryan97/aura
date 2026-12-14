"""A program used on its own page as a person uses it (core/rebuilding/used_as_a_person_uses_it.py): what only its page shows.

Bryan, 6 December 2026: "boundaries. and things actually showing up/acting reliably and not breaking in app". Her checks of an
app read its state and what it shows (core/making/frame.js); a control drawn under something else, keys that go elsewhere as a
field is typed in, and what a press raises on the page are seen only by using the page, in the engine her apps open in too.
"""
from __future__ import annotations

from functools import partial

import pytest

from core.making.design import Design, Rule
from core.making.trying import page_of
from core.rebuilding.how_finished_it_is import what_is_unfinished
from core.rebuilding.used_as_a_person_uses_it import a_webkit, used_as_a_person
from core.runtime.page_gateway import get_page_gateway

pytestmark = pytest.mark.asyncio

_BOOKS = """({
  initial() { return { books: [], title: "", pages: 0, next: 1 }; },
  update(s, e) {
    if (e.type === "input" && e.name === "title") s.title = e.value;
    if (e.type === "input" && e.name === "pages") s.pages = e.value;
    if (e.type === "do" && e.name === "add" && String(s.title).trim()) { s.books.push({ id: s.next, title: s.title.trim(), pages: s.pages }); s.next += 1; s.title = ""; s.pages = 0; }
  },
  view(s, ui) { return ui.column(ui.title("Books"), ui.input("Title", "title", s.title), ui.number("Pages", "pages", s.pages, { min: 0 }),
    ui.button("Add book", "add"), ...s.books.map((b) => ui.text(b.title + ", " + b.pages + " pages"))); },
})"""


def _page(tmp_path, code: str = _BOOKS, after: str = ""):
    design = Design(name="Books", kind="app", about="Books read.", rules=[Rule(says="books are kept", of="books")], state={})
    path = tmp_path / "books.html"
    path.write_text(page_of(design, code, after=after), encoding="utf-8")
    return path


async def _used(path, engine: str = "chromium"):
    from playwright.async_api import async_playwright

    async def opened(page):
        await get_page_gateway().go_to(page, path.resolve().as_uri(), source="test.used_as_a_person")

    async with async_playwright() as started:
        try:
            browser = await getattr(started, engine).launch(headless=True)
        except Exception as exc:  # noqa: BLE001 - a host without the engine skips it
            pytest.skip(f"no {engine} here: {exc}")
        try:
            context = await browser.new_context(viewport={"width": 1180, "height": 760})
            return await used_as_a_person(await context.new_page(), opened, seconds=20)
        finally:
            await browser.close()


async def test_an_app_that_works_on_its_page_shows_nothing_and_was_used(tmp_path):
    used = await _used(_page(tmp_path))
    assert used.found == []
    assert used.typed >= 7 and used.pressed >= 1, used.how_much()


async def test_a_control_with_something_drawn_over_it_is_told(tmp_path):
    over = ('document.head.appendChild(Object.assign(document.createElement("style"), { textContent: '
            '"main { position: relative; } main::after { content: \'\'; position: absolute; inset: 0; z-index: 5; }" }));')
    used = await _used(_page(tmp_path, after=over))
    assert any("“Add book” cannot be used where it is drawn" in f for f in used.found), used.found


async def test_a_field_drawn_again_as_it_is_typed_in_loses_the_keys(tmp_path):
    """What it shows begins with another kind of thing once a title is begun, and the window draws all of it again: the field
    being typed in is gone."""
    again = _BOOKS.replace("view(s, ui) { return ui.column(", "view(s, ui) { return (s.title ? ui.card : ui.column)(")
    used = await _used(_page(tmp_path, again))
    assert any("typing" in f and "into “Title”" in f and ("keys went to" in f or "drawn again" in f) for f in used.found), used.found


async def test_what_a_press_raises_on_the_page_is_told_with_where(tmp_path):
    """The window catches what its program raises, says so and goes on; what is raised is still told."""
    raises = _BOOKS.replace('if (e.type === "do" && e.name === "add" && String(s.title).trim()) {',
                            'if (e.type === "do" && e.name === "add" && /[^\\x00-\\x7f]/.test(s.title)) throw new Error("only plain letters are kept");\n'
                            '    if (e.type === "do" && e.name === "add" && String(s.title).trim()) {')
    used = await _used(_page(tmp_path, raises))
    assert any("“Add book” pressed, it raised" in f and "only plain letters are kept" in f for f in used.found), used.found


async def test_it_is_used_in_webkit_the_engine_her_apps_open_in(tmp_path):
    async with a_webkit() as webkit:
        if webkit is None:
            pytest.skip("no WebKit here")
    used = await _used(_page(tmp_path), engine="webkit")
    assert used.found == [] and used.typed >= 7, (used.found, used.how_much())


async def test_finishing_uses_it_and_tells_what_using_it_showed_first(tmp_path):
    from playwright.async_api import async_playwright

    from core.making.experiment_browser import ExperimentBrowser, open_trial

    over = ('document.head.appendChild(Object.assign(document.createElement("style"), { textContent: '
            '"main { position: relative; } main::after { content: \'\'; position: absolute; inset: 0; z-index: 5; }" }));')
    path = _page(tmp_path, after=over)
    async with async_playwright() as started:
        browser = await started.chromium.launch(headless=True)
        try:
            experiment = ExperimentBrowser(browser, tmp_path)
            open_document = partial(open_trial, experiment, source="test.used_as_a_person", timeout_ms=5_000)
            async with a_webkit(lambda webkit: ExperimentBrowser(webkit, tmp_path)) as webkit:
                seen = await what_is_unfinished(path, browser=experiment, open_document=open_document, used_for=15, webkit=webkit)
        finally:
            await browser.close()
    assert seen.in_use and seen.found[: len(seen.in_use)] == seen.in_use
    assert any("“Add book” cannot be used where it is drawn" in f for f in seen.in_use), seen.in_use
    assert len(seen.used) == (2 if webkit is not None else 1), seen.used
    # What WebKit shows as Chromium does is told once.
    assert not any(f.startswith("in WebKit") and "Add book" in f for f in seen.in_use), seen.in_use


_CLOCK = '''({
  initial() { return { t: 0, x: W / 2 }; },
  update(s, e) { if (e.type === "tick") s.t += e.dt; if (e.type === "pointer") s.x = e.x; },
  hud(s) { return [{ label: "Time", value: s.t.toFixed(2) }]; },
  draw(s, g) { g.clear("#10161c"); g.circle(s.x, H / 2, 20, "#ffd977"); },
})'''


async def test_a_game_can_be_paused_with_the_mouse_while_what_it_shows_above_it_changes():
    """LIVE 6 December 2026, used as a person uses it, a hedgehog game's Pause could not be pressed: the bar above the game was
    drawn again each time a figure in it changed, Pause with it, so that a press began on one button and ended on another."""
    import tempfile
    from pathlib import Path

    from playwright.async_api import async_playwright

    from core.making.design import Control

    design = Design(name="Clock", kind="game", about="A clock.", rules=[Rule(says="time passes")], state={},
                    controls=[Control(input="pointer", does="moves the light")])
    with tempfile.TemporaryDirectory() as there:
        path = Path(there) / "clock.html"
        path.write_text(page_of(design, _CLOCK), encoding="utf-8")
        async with async_playwright() as started:
            browser = await started.chromium.launch(headless=True)
            try:
                page = await browser.new_page(viewport={"width": 1180, "height": 760})
                await page.goto(path.as_uri())
                await page.keyboard.press("Space")
                await page.wait_for_timeout(300)
                x, y = await page.evaluate("() => { const r = document.querySelector('.hud button').getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; }")
                await page.mouse.move(x, y)
                await page.mouse.down()
                await page.wait_for_timeout(120)
                await page.mouse.up()
                await page.wait_for_timeout(100)
                assert await page.locator(".over h1").all_inner_texts() == ["Paused"]
            finally:
                await browser.close()


async def test_what_it_raises_as_it_opens_is_told_once(tmp_path):
    """A program kept on 24 November 2026 raised as it opened, and using it told nothing, for what was raised as it opened was
    let go before it was looked at."""
    broken = _BOOKS.replace("view(s, ui) { return ui.column(", 'view(s, ui) { if (!s.books.length) throw new Error("no shelf to show"); return ui.column(')
    used = await _used(_page(tmp_path, broken))
    told = [f for f in used.found if "no shelf to show" in f]
    assert told and told[0].startswith("as it opens, it raised"), used.found
    assert len(told) == 1, told


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
async def test_browser_sanitized_link_and_email_values_pass_as_typed(tmp_path, engine):
    path = tmp_path / "validated.html"
    path.write_text(
        '<!doctype html><title>Contact</title><label>Site <input type="url"></label>'
        '<label>Email <input type="email"></label>',
        encoding="utf-8",
    )
    result = await _used(path, engine)
    assert result.typed == 6 and result.found == []


async def test_one_browser_timeout_leaves_coverage_open_and_keeps_the_other_browsers_evidence(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from playwright.async_api import TimeoutError as BrowserTimeout

    from core.rebuilding import how_finished_it_is
    from core.rebuilding.used_as_a_person_uses_it import Used

    chromium, webkit = object(), object()
    close = AsyncMock()

    def engine(identity):
        context = SimpleNamespace(new_page=AsyncMock(return_value=identity), close=close)
        return SimpleNamespace(new_context=AsyncMock(return_value=context))

    async def use(page, opened, *, seconds):
        if page is webkit:
            raise BrowserTimeout("the browser did not respond")
        return Used(found=["the control is occluded"], pressed=1, out_of_time=True)

    monkeypatch.setattr("core.rebuilding.used_as_a_person_uses_it.used_as_a_person", use)
    seen = how_finished_it_is.Unfinished()
    assert await how_finished_it_is._used(tmp_path / "program.html", "", engine(chromium), engine(webkit),
                                         None, 1.0, seen) == ["the control is occluded"]
    assert len(seen.unchecked_use) == 2
    assert "time limit" in seen.unchecked_use[0] and "WebKit" in seen.unchecked_use[1]
    assert close.await_count == 2
