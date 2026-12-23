"""The panel shows one work's session and nothing of another's, whenever its answers come."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

_STATIC = Path(__file__).resolve().parents[1] / "interface" / "static"
#: A stand-in for the routes: the first work is slow to answer, and its stream breaks as it opens, so it is asked for by polling.
_PAGE = """<!doctype html><html><body><div id="workbench" class="wb wb-wide" style="width:1200px;height:800px"></div><script>
const rows = (id, n) => Array.from({ length: n }, (_, i) => ({ n: i + 1, at: 1, what: 'code', name: 'draw', language: 'javascript', code: `// ${id} ${i}\\nconst of_${id} = ${i};` }));
const work = (id, after) => ({ id, title: id, kind: 'program', state: 'going', began: 1, ended: 0, now: { what: 'Writing', is_writing: false }, stalled: '', happened: rows(id, 3).filter((r) => r.n > after) });
const late = (ms, body) => new Promise((ok) => setTimeout(() => ok({ ok: true, json: async () => body }), ms));
window.fetch = (url) => {
  const u = new URL(url, 'http://x'); const p = u.pathname.split('/').filter(Boolean);
  if (u.pathname === '/api/work') return late(1, { works: [work('one', 1e9), work('two', 1e9)] });
  if (p[3] === 'program') return late(p[2] === 'one' ? 700 : 20, { parts: { draw: `const of_${p[2]} = 1;` }, language: 'javascript' });
  return late(p[2] === 'one' ? 700 : 20, work(p[2], Number(u.searchParams.get('after') || 0)));
};
window.EventSource = class { constructor(url) { this.l = {}; const u = new URL(url, 'http://x'); const id = u.pathname.split('/')[3]; this.id = id;
  setTimeout(() => { if (this.closed) return; if (id === 'one') this.onerror && this.onerror(); else (this.l.seen || (() => {}))({ data: JSON.stringify(work(id, Number(u.searchParams.get('after') || 0))) }); }, 30); }
  addEventListener(k, f) { this.l[k] = f; } close() { this.closed = true; } };
</script><script>%s</script><script>window.it = mountWorkbench(document.getElementById('workbench'), { wide: true });</script></body></html>"""


@pytest.fixture
def page_text(tmp_path):
    path = tmp_path / "bench.html"
    path.write_text(_PAGE % (_STATIC / "workbench.js").read_text(encoding="utf-8"), encoding="utf-8")
    return path


def test_what_is_asked_of_one_work_is_not_shown_in_another(page_text):
    """LIVE 24 November 2026: the code of one session was shown in another. An answer that came after another work was chosen
    was drawn into it, and the same happenings came by both ways and were drawn twice."""
    api = pytest.importorskip("playwright.async_api")

    async def go():
        async with api.async_playwright() as started:
            try:
                browser = await started.chromium.launch(headless=True)
            except api.Error as exc:
                pytest.skip(f"no browser: {exc}")
            page = await browser.new_page()
            await page.goto(page_text.as_uri())
            await page.wait_for_selector("[data-work=one]")
            await page.click("[data-work=one]")
            await page.click("[data-tab=code]")
            await page.wait_for_timeout(1700)  # its stream has broken, and it has been asked for
            await page.click("[data-work=two]")
            await page.wait_for_timeout(2600)
            seen = await page.evaluate("""() => ({ log: document.querySelector('.wb-log').textContent, beside: document.querySelector('.wb-view').textContent,
              cards: document.querySelectorAll('.wb-card.code').length, title: document.querySelector('.wb-title').textContent })""")
            await page.evaluate("document.querySelectorAll('.wb-card.code').forEach((d) => { d.open = true; })")
            await page.wait_for_timeout(100)
            whole = await page.evaluate("document.querySelector('.wb-log').textContent")
            # Back and forth, with what one is slow to say still on its way.
            await page.click("[data-work=one]")
            await page.wait_for_timeout(40)
            await page.click("[data-work=two]")
            await page.wait_for_timeout(1500)
            again = await page.evaluate("() => [document.querySelector('.wb-log').textContent, document.querySelector('.wb-view').textContent, document.querySelectorAll('.wb-card.code').length]")
            await browser.close()
            return seen, whole, again

    seen, whole, again = asyncio.run(go())
    assert seen["title"] == "two" and seen["cards"] == 3, json.dumps(seen)
    assert "of_two" in seen["beside"] and "of_one" not in seen["beside"] and "of_one" not in whole
    assert "of_one" not in again[0] + again[1] and again[2] == 3


def test_what_outlives_a_watch_is_not_shown_in_it():
    """What was begun while a work was watched, and goes on after, is not the work's."""
    from core.brain.llm import what_is_being_written as written

    seen: list[str] = []

    async def go():
        async def later():
            await asyncio.sleep(0.05)
            return written.watch_for("after")

        with written.watched(lambda text, _tokens: seen.append(text)):
            assert written.watch_for("during")
            task = asyncio.ensure_future(later())
            written.pass_on({"id": "during", "written": "mine", "written_at": 0})
        written.pass_on({"id": "during", "written": " and another's", "written_at": 4})
        assert not await task

    asyncio.run(go())
    written.forget("during")
    assert seen == ["mine"]


_NARROW = """<!doctype html><html><head><style>%s</style></head><body><div id="workbench" class="wb" style="width:820px;height:800px;position:relative"></div><script>
const work = (id, name, title) => ({ id, name, title, kind: 'program', state: id === 'one' ? 'going' : 'held', retention_busy: id === 'one', began: 1, ended: id === 'one' ? 0 : 2, now: {}, stalled: '', hers: id === 'two', happened: [] });
window.fetch = async (url) => { const u = new URL(url, 'http://x'), p = u.pathname.split('/').filter(Boolean);
  const all = [work('one', 'Supper Week', 'A little app for planning a week of suppers'), work('two', '', 'A tide table with a bell')];
  all[1].project = {bytes: 1048576, purpose: 'Evaluate a local navigation hypothesis.', temporary: true, expires_at: 2000000000, sandboxed: true};
  if (u.pathname === '/api/work') return { ok: true, json: async () => ({
    works: all, experiments: {slots: 1, slot_limit: 3, bytes: 1048576, byte_limit: 134217728, volume_free_bytes: 1073741824}
  }) };
  if (u.pathname === '/api/her_own_time') return { ok: true, json: async () => ({ doing: {}, before: {}, choices: [], finding_out: [], learned: {} }) };
  return { ok: true, json: async () => ({ ...all.find((w) => w.id === p[2]), happened: [] }) }; };
window.EventSource = class { constructor() {} addEventListener() {} close() {} };
</script><script>%s</script><script>window.it = mountWorkbench(document.getElementById('workbench'), {});</script></body></html>"""


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_in_a_narrow_panel_her_works_are_chosen_from_a_list_of_its_own_by_their_names(tmp_path, engine):
    """27 November 2026, Bryan, of the panel in her window: the works were chosen from the browser's own list, each by the first
    words of what was asked, and "polish on the actual panel needs work too"."""
    api = pytest.importorskip("playwright.async_api")
    path = tmp_path / "narrow.html"
    path.write_text(_NARROW % tuple(
        (_STATIC / name).read_text(encoding="utf-8") for name in ("workbench.css", "workbench.js")
    ), encoding="utf-8")

    async def go():
        async with api.async_playwright() as started:
            try:
                browser = await getattr(started, engine).launch(headless=True)
            except api.Error as exc:
                pytest.skip(f"no browser: {exc}")
            page = await browser.new_page()
            await page.goto(path.as_uri())
            await page.wait_for_function("document.querySelector('.wb-title').textContent === 'Supper Week'")
            seen = {"selects": await page.locator("select").count(), "sub": await page.locator(".wb-sub").text_content(), "shut": await page.locator(".wb-menu").is_hidden()}
            await page.click(".wb-switch")
            seen["listed"] = await page.locator(".wb-menu .wb-item-name").all_text_contents()
            seen["tag"] = await page.locator(".wb-menu [data-work=two] .wb-tag").count()
            seen["changes"] = await page.locator(".wb-menu [data-open-page]").get_attribute("data-open-page")
            seen["focus"] = await page.evaluate("document.activeElement.dataset.work")
            await page.keyboard.press("ArrowDown")
            await page.keyboard.press("Enter")
            await page.wait_for_function("document.querySelector('.wb-title').textContent === 'A tide table with a bell'")
            seen["after"] = [await page.locator(".wb-menu").is_hidden(), await page.locator(".wb-sub").text_content()]
            delete = page.get_by_role("button", name="Delete", exact=True)
            keep = page.get_by_role("button", name="Keep", exact=True)
            assert await delete.is_visible() and await keep.is_visible()
            assert await delete.is_enabled() and await keep.is_enabled()
            button_box = await delete.bounding_box()
            log_box = await page.locator(".wb-session").bounding_box()
            assert button_box["y"] + button_box["height"] <= log_box["y"]
            assert "1/3 slots" in await page.locator(".wb-budget").inner_text()
            await page.get_by_text("Project details", exact=True).click()
            assert await page.get_by_text("Evaluate a local navigation hypothesis.").is_visible()
            await page.click(".wb-switch")
            await page.keyboard.press("Escape")
            seen["escaped"] = await page.locator(".wb-menu").is_hidden()
            await browser.close()
            return seen

    seen = asyncio.run(go())
    assert seen["selects"] == 0 and seen["shut"] and seen["sub"] == "A little app for planning a week of suppers", seen
    assert seen["listed"] == ["Supper Week", "A tide table with a bell", "Her own time", "Her own source"] and seen["tag"] == 1, seen
    # What she changed in her own source is reached from here, and is no page nothing opens (tests/test_the_shipped_inventory_has_no_orphans.py).
    assert seen["changes"] == "/static/what_she_changed.html", seen
    assert seen["focus"] == "one" and seen["after"] == [True, ""] and seen["escaped"], seen


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_deferred_work_can_resume_without_program_checks(tmp_path, engine):
    api = pytest.importorskip("playwright.async_api")
    page_file = tmp_path / "deferred.html"
    page_file.write_text("""<!doctype html><html><body>
<div id="workbench" class="wb" style="width:820px;height:800px;position:relative"></div><script>
const work = {id: 'reading', title: 'Read the local collection', state: 'done', progress: 'deferred',
  can_resume: true, now: {}, happened: [], saved_checks: null};
window.calls = [];
window.fetch = async (url, options) => {
  window.calls.push([url, options?.method]);
  return {ok: true, json: async () => url === '/api/work' ? {works: [work]} : work};
};
window.EventSource = class {
  addEventListener(kind, handler) {
    if (kind === 'seen') setTimeout(() => handler({data: JSON.stringify(work)}), 0);
  }
  close() {}
};
</script><script>""" + (_STATIC / "workbench.js").read_text(encoding="utf-8") + """
</script><script>mountWorkbench(document.getElementById('workbench'), {});</script></body></html>""", encoding="utf-8")

    async def go():
        async with api.async_playwright() as started:
            try:
                browser = await getattr(started, engine).launch(headless=True)
            except api.Error as exc:
                pytest.skip(f"no browser: {exc}")
            page = await browser.new_page()
            await page.goto(page_file.as_uri())
            await api.expect(page.locator(".wb-state")).to_have_text("Deferred")
            await page.get_by_title("Resume work", exact=True).click()
            await page.wait_for_function("calls.some(([url, method]) => url === '/api/work/reading/again' && method === 'POST')")
            await browser.close()

    asyncio.run(go())


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
async def test_screen_work_shows_its_verified_disposition_and_result_once(page_text, engine):
    api = pytest.importorskip("playwright.async_api")
    async with api.async_playwright() as started:
        try:
            browser = await getattr(started, engine).launch(headless=True)
        except api.Error as exc:
            pytest.skip(f"no browser: {exc}")
        page = await browser.new_page()
        await page.goto(page_text.as_uri())
        await page.wait_for_selector("[data-work=one]")
        await page.evaluate("""() => {
          const work = {id: 'screen', title: 'Collect reports', kind: 'at_the_screen', state: 'done',
            progress: 'partly', now: {}, happened: [{n: 1, what: 'completion', progress: 'partly',
            words: 'Found **three** reports. <img src=x> One was unreadable.'}]};
          window.fetch = async (url) => ({ok: true, json: async () => url === '/api/work' ? {works:[work]} : work});
          window.EventSource = class {
            addEventListener(kind, handler) {
              if (kind === 'seen') setTimeout(() => { for (let i = 0; i < 2; i++) handler({data: JSON.stringify(work)}); }, 0);
            }
            close() {}
          };
          const node = document.createElement('div');
          node.id = 'second';
          node.className = 'wb';
          document.body.appendChild(node);
          mountWorkbench(node, {});
        }""")
        pane = page.locator("#second")
        await api.expect(pane.locator(".wb-state")).to_have_text("Partially complete")
        await api.expect(pane.locator(".wb-outcome")).to_have_count(1)
        await api.expect(pane.locator(".wb-outcome strong")).to_have_text("three")
        await api.expect(pane.locator(".wb-outcome img")).to_have_count(0)
        await browser.close()


def test_catalogue_removal_unloads_the_last_project_preview(tmp_path):
    api = pytest.importorskip("playwright.async_api")
    source = (_STATIC / "workbench.js").read_text(encoding="utf-8")
    page_file = tmp_path / "removed.html"
    page_file.write_text("""<!doctype html><div id="workbench"></div><script>
const work = {id: 'old', title: 'A project', state: 'done', progress: 'partly', made: 'index.html', now: {},
  saved_checks: {passing: 9, total: 12}, happened: [
    {n: 1, what: 'tried', title: 'Last candidate', good: 7, of: 13, results: [{name: 'Last candidate failed', ok: false}]}
  ]
};
window.catalogue = [work];
window.fetch = async () => ({ok: true, json: async () => ({works: window.catalogue})});
window.EventSource = class {
  addEventListener(kind, handle) {
    if (kind === 'seen') setTimeout(() => handle({data: JSON.stringify(work)}), 0);
  }
  close() { window.streamClosed = true; }
};
</script><script>""" + source + """</script><script>
window.it = mountWorkbench(document.getElementById('workbench'), {wide: true});
</script>""", encoding="utf-8")

    async def go():
        async with api.async_playwright() as started:
            try:
                browser = await started.chromium.launch(headless=True)
            except api.Error as exc:
                pytest.skip(f"no browser: {exc}")
            page = await browser.new_page()
            await page.goto(page_file.as_uri())
            await page.wait_for_function("document.querySelector('.wb-state').textContent === 'Partially complete'")
            await page.get_by_role("tab", name="Checks 9/12").click()
            assert await page.get_by_text("Saved program · 9 of 12 passing").is_visible()
            assert await page.get_by_role("heading", name="Latest trial · 7 of 13 passing").is_visible()
            assert await page.get_by_text("Last candidate failed", exact=True).last.is_visible()
            await page.click("[data-tab=preview]")
            await page.wait_for_selector("iframe[data-src^='/api/work/old/']", state="attached")
            await page.evaluate("async () => { window.catalogue = []; await window.it.show(); }")
            assert await page.locator("iframe").count() == 0
            assert await page.locator(".wb-title").inner_text() == "Work"
            assert await page.evaluate("window.streamClosed")
            await browser.close()

    asyncio.run(go())


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_unchecked_final_checks_are_visible_without_becoming_failures(tmp_path, engine):
    api = pytest.importorskip("playwright.async_api")
    source = (_STATIC / "workbench.js").read_text(encoding="utf-8")
    fixture = _PAGE.replace(
        "happened: rows(id, 3).filter((r) => r.n > after)",
        """
        saved_checks: { passing: 1, total: 2, unchecked: 1 },
        happened: [{
          n: 1, at: 1, what: 'tried', title: 'Final page checks', good: 1, of: 2, unchecked: 1,
          results: [
            { name: 'It loads', ok: true },
            { name: 'It can be used', ok: false, measured: false, why: 'Browser did not respond.' },
          ],
        }].filter((r) => r.n > after)
        """,
    )
    path = tmp_path / "workbench.html"
    path.write_text(fixture % source, encoding="utf-8")

    async def go():
        async with api.async_playwright() as started:
            try:
                browser = await getattr(started, engine).launch(headless=True)
            except api.Error as exc:
                pytest.skip(f"no browser: {exc}")
            try:
                page = await browser.new_page()
                await page.goto(path.as_uri())
                await page.click("[data-work=two]")
                await page.click("[data-tab=checks]")
                await page.locator(".wb-score").filter(has_text="1 unchecked").wait_for()
                unchecked = page.locator(".wb-view .wb-checks li.unchecked")
                assert await unchecked.count() == 1
                assert "Browser did not respond." in await unchecked.inner_text()
                assert await page.locator(".wb-view .wb-checks li.no").count() == 0
            finally:
                await browser.close()

    asyncio.run(go())
