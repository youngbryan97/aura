"""How finished a program looks and handles, measured rather than judged.

A program can do every feature it was asked for and still be unfinished: two
buttons drawn on top of each other, a label cut off, grey text on grey, a
window that scrolls sideways when it is made narrower, a button with no name a
screen reader could say, a control that does nothing when used. Each of those
is a fact about the page that can be measured, at the size a desktop window
opens at and at a narrow one, and each is a thing a person notices.

``what_is_unfinished`` measures them. ``finishing`` hands what was measured to
her model as the thing to mend, in the program's own style, and keeps a mend
only when there is less unfinished afterwards and every check that held still
holds.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.rebuilding.checks_a_person_makes import Check
from core.rebuilding.the_program_as_built import Part, ProgramAsBuilt
from core.runtime.page_gateway import get_page_gateway, page_script

logger = logging.getLogger("Rebuilding.Finish")

__all__ = ["Unfinished", "finishing", "what_is_unfinished"]

#: The window sizes it is looked at in: a desktop window, and one made narrow.
SIZES = ((1280, 860), (820, 860))

#: Text contrast below which text is hard to read (WCAG AA, body text).
LEAST_CONTRAST = 4.5

#: How many mends are tried before it is left as it is.
MENDS = 2

_MEASURED = page_script(r"""
(() => {
  const shown = (el) => { const r = el.getBoundingClientRect(); const s = getComputedStyle(el);
    return r.width > 1 && r.height > 1 && s.visibility !== 'hidden' && s.display !== 'none' && Number(s.opacity) > 0.05; };
  const name = (el) => (el.getAttribute('aria-label') || el.getAttribute('title') || el.innerText || el.value || el.getAttribute('placeholder') || '').trim();
  const say = (el) => (name(el) || el.tagName.toLowerCase()).slice(0, 40);
  const controls = [...document.querySelectorAll('button, select, input:not([type=hidden]), textarea, [role=button], [role=menuitem], a[href]')].filter(shown);
  const found = [];
  for (let i = 0; i < controls.length; i++) {
    const a = controls[i].getBoundingClientRect();
    for (let j = i + 1; j < controls.length; j++) {
      if (controls[i].contains(controls[j]) || controls[j].contains(controls[i])) continue;
      const b = controls[j].getBoundingClientRect();
      const w = Math.min(a.right, b.right) - Math.max(a.left, b.left), h = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
      if (w > 4 && h > 4) found.push(`"${say(controls[i])}" and "${say(controls[j])}" are drawn over each other`);
    }
    const el = controls[i];
    if (!name(el) && !el.querySelector('img[alt], svg title')) found.push(`a ${el.tagName.toLowerCase()} has no name a person or a screen reader could say`);
    if (/^(BUTTON|A)$/.test(el.tagName) && el.scrollWidth > el.clientWidth + 2 && getComputedStyle(el).overflow !== 'visible') found.push(`the text of "${say(el)}" is cut off`);
  }
  if (document.documentElement.scrollWidth > innerWidth + 2) found.push(`the window scrolls sideways at ${innerWidth} pixels wide`);
  // A colour as the page computes it: rgb() with channels to 255, or color(srgb ...) with channels to 1, which is what a mix of
  // two colours comes to. LIVE 5 December 2026 a card mixed from two light colours was read as black, and its dark words as
  // standing out 1.4 to 1 from it.
  const channels = (c) => { const m = (c.replace(/^color\(\s*srgb/, "").match(/[\d.]+(e-?\d+)?/g) || [0, 0, 0]).map(Number); const scale = /^color\(/.test(c) ? 1 : 255;
    return [m.slice(0, 3).map((x) => x / scale), m.length >= 4 ? m[3] : 1]; };
  const lum = (c) => { const v = channels(c)[0].map((x) => (x <= 0.03928 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4)));
    return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]; };
  const opaque = (c) => { const [v, alpha] = channels(c); return v.length >= 3 && alpha > 0.5; };
  const behind = (el) => { for (let e = el; e; e = e.parentElement) { const bg = getComputedStyle(e).backgroundColor; if (opaque(bg)) return bg; } return 'rgb(255,255,255)'; };
  const seen = new Set();
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walk.nextNode()) {
    const el = walk.currentNode.parentElement;
    if (!el || seen.has(el) || !walk.currentNode.nodeValue.trim() || !shown(el)) continue;
    seen.add(el);
    const s = getComputedStyle(el);
    const a = lum(s.color), b = lum(behind(el));
    const ratio = (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
    const large = parseFloat(s.fontSize) >= 24 || (parseFloat(s.fontSize) >= 18.5 && Number(s.fontWeight) >= 700);
    if (ratio < (large ? 3 : %LEAST%)) found.push(`"${walk.currentNode.nodeValue.trim().slice(0, 30)}" is hard to read (contrast ${ratio.toFixed(1)} to 1)`);
  }
  return [...new Set(found)].slice(0, 40);
})()
""".replace("%LEAST%", str(LEAST_CONTRAST)))

#: Using each control once, after some text is typed and selected, and seeing
#: whether the page changed, opened something, or saved something.
_DOES_SOMETHING = page_script(r"""
async () => {
  const shown = (el) => { const r = el.getBoundingClientRect(); return r.width > 1 && r.height > 1; };
  // What the program shows, not the frame's own "Edited" mark, which any command sets.
  const part = (sel) => [...document.querySelectorAll(sel)].map((el) => el.innerHTML + '|' + getComputedStyle(el).cssText.length + getComputedStyle(el).backgroundColor + getComputedStyle(el).color).join('#');
  const state = () => part('#app-work, #app-side, #app-status, #app-notice.shown, [role=dialog]') + ':' + document.documentElement.className + document.body.className
    + ':' + getComputedStyle(document.body).backgroundColor + ':' + (getSelection() + '') + ':' + window.__appPrinted + ':' + app.name;
  const dead = [];
  const ids = [...new Set([...document.querySelectorAll('[data-command]')].map((el) => el.getAttribute('data-command')))];
  for (const id of ids) {
    const c = app.commands.get(id);
    if (!c || !c.run) continue;
    if (app.side) app.side(null);
    const place = document.querySelector('#app-work [contenteditable=true], #app-work textarea, #app-work input');
    if (place) { place.focus(); if (place.isContentEditable && !place.innerText.trim()) document.execCommand('insertText', false, 'Some words to try it on'); document.execCommand('selectAll'); }
    // A command greyed out as not applying here, as the page now stands (a table's rows with no table,
    // Select all with all selected), is not one that does nothing.
    if (app.applies && !app.applies(c)) continue;
    const before = state();
    let downloaded = false;
    const real = URL.createObjectURL; URL.createObjectURL = (b) => { downloaded = true; return real(b); };
    try { await Promise.race([app.run(id), new Promise((r) => setTimeout(r, 600))]); } catch (e) { /* an error is counted elsewhere */ }
    URL.createObjectURL = real;
    await new Promise((r) => setTimeout(r, 150));
    // Asking for a file to open is doing something, though the page shows nothing until one is given.
    const askedForAFile = !!document.querySelector('input[type=file]');
    const after = state();
    document.querySelectorAll('.app-dialog-back').forEach((d) => d.remove());
    document.querySelectorAll('input[type=file]').forEach((d) => d.remove());
    if (before === after && !downloaded && !askedForAFile) dead.push(c.label);
  }
  return dead;
}
""")


@dataclass
class Unfinished:
    """What was measured as unfinished, and where."""

    found: list[str] = field(default_factory=list)
    dead: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    #: How much of it was used as a person uses it, in each browser it was used in, and what that showed (in ``found`` too).
    used: list[str] = field(default_factory=list)
    in_use: list[str] = field(default_factory=list)
    unchecked_use: list[str] = field(default_factory=list)

    def count(self) -> int:
        return len(self.found) + len(self.dead) + len(self.errors)

    def said(self) -> str:
        lines = [*self.found, *(f'using "{d}" changes nothing' for d in self.dead), *(f"the page says: {e}" for e in self.errors)]
        return "; ".join(lines[:30]) or "nothing"


async def what_is_unfinished(
    path: Path, *, browser: Any = None, open_document: Callable[[Any, Path], Awaitable[Any]] | None = None,
    used_for: float = 0.0, webkit: Any = None, measured: bool = True,
) -> Unfinished:
    """Measure the program at ``path`` at each window size, and use each of its commands once. With ``used_for``, use it for
    about that many seconds as a person does (core/rebuilding/used_as_a_person_uses_it.py), and as long again in ``webkit``
    where it is given, the engine her apps open in; what is found there and not in ``browser`` says where it was found.
    Without ``measured`` it is only used, as a game is: what a game draws is not laid out as a page is."""
    owned = None
    if browser is None:
        from playwright.async_api import async_playwright

        owned = await async_playwright().start()
        browser = await owned.chromium.launch(headless=True)
    seen = Unfinished()
    try:
        url = await asyncio.to_thread(lambda: Path(path).resolve().as_uri()) if open_document is None else ""
        for wide, tall in SIZES if measured else ():
            context = await browser.new_context(viewport={"width": wide, "height": tall}, accept_downloads=True)
            try:
                page = await context.new_page()
                page.on("pageerror", lambda why: seen.errors.append(str(why)[:200]))
                if open_document is None:
                    await get_page_gateway().go_to(page, url, source="how_finished_it_is.what_is_unfinished")
                else:
                    await open_document(page, path)
                await page.wait_for_timeout(300)
                seen.found.extend(f for f in await get_page_gateway().read(page, _MEASURED) if f not in seen.found)
                if wide == SIZES[0][0]:
                    seen.dead = list(await get_page_gateway().read(page, _DOES_SOMETHING))
            finally:
                await context.close()
        if used_for > 0:
            seen.in_use = await _used(path, url, browser, webkit, open_document, used_for, seen)
            seen.found[:0] = seen.in_use
    finally:
        if owned is not None:
            await browser.close()
            await owned.stop()
    seen.errors = sorted(set(seen.errors))[:10]
    return seen


async def _used(path: Path, url: str, browser: Any, webkit: Any, open_document: Callable[[Any, Path], Awaitable[Any]] | None,
                seconds: float, seen: Unfinished) -> list[str]:
    """What using it as a person does shows, in ``browser`` and then in ``webkit``."""
    from playwright.async_api import Error as BrowserError

    from core.rebuilding.used_as_a_person_uses_it import used_as_a_person

    async def opened(page: Any) -> None:
        if open_document is None:
            await get_page_gateway().go_to(page, url, source="how_finished_it_is.used")
        else:
            await open_document(page, path)

    async def one(engine: Any, where: str) -> tuple[str, Any]:
        context = await engine.new_context(viewport={"width": SIZES[0][0], "height": SIZES[0][1]})
        try:
            return where, await used_as_a_person(await context.new_page(), opened, seconds=seconds)
        finally:
            await context.close()

    # Both engines are used at once, and what each shows is told in the same order as when one followed the other. MEASURED
    # 7 December 2026 on her film app's page, six runs each way: a median of 17.3 s one after the other and 9.8 s at once,
    # with the same use counted, and the same 26 findings where every press raised.
    engines = [(engine, where) for engine, where in (
        (browser, ""), (webkit, "in WebKit, which it opens in as an app, "),
    ) if engine is not None]
    runs = await asyncio.gather(*(one(engine, where) for engine, where in engines), return_exceptions=True)
    found: list[str] = []
    for (_, label), observation in zip(engines, runs, strict=True):
        if isinstance(observation, (BrowserError, OSError, TimeoutError)):
            seen.unchecked_use.append(f"{label}the browser could not complete the check ({type(observation).__name__})")
            continue
        if isinstance(observation, BaseException):
            raise observation
        where, used = observation
        seen.used.append(where + used.how_much())
        if used.out_of_time:
            seen.unchecked_use.append(f"{where}the interaction check reached its time limit")
        # Each engine words what is raised its own way: what is raised at the same place is told once.
        told = {_raised_where(f) for f in found}
        found.extend(where + said for said in used.found if _raised_where(said) not in told)
    return found


def _raised_where(said: str) -> str:
    return said.split(" it raised ")[0] + " it raised" if " it raised " in said else said


async def finishing(
    program: ProgramAsBuilt, holding: list[Check], ask: Any, tried: Any, scratch: Path, *, browser: Any = None,
) -> tuple[ProgramAsBuilt, Unfinished]:
    """Mend what is measured unfinished, keeping a mend only when less is unfinished and every check still holds."""
    from core.rebuilding.writing_it_part_by_part import FRAME_API, _does_not_parse, _write

    await asyncio.to_thread(program.write, scratch)
    now = await what_is_unfinished(scratch, browser=browser)
    for _ in range(MENDS):
        if not now.count():
            break
        shown = "\n".join(f"--- part {p.name!r}\n{p.code[:2500]}" for p in program.parts)[:14000]
        written = await _write(ask, (
            f"{program.title} works, and is not finished. Measured on it: {now.said()}.\n"
            "Write one part named \"finish\" that mends these: CSS in `style` for how it looks (keep its look and colours, "
            "fix overlaps, cut-off text, contrast and narrow windows), and code that gives controls their missing names "
            "and makes each control that changes nothing do what its name says. Change nothing that works.\n\n"
            f"Its parts:\n{shown}\n\nIts style:\n{program.style[:4000]}\n\n{FRAME_API}"
        ))
        if written is None or await _does_not_parse(written.code):
            continue
        candidate = program.with_part(Part("finish", written.code, ["finish"]))
        candidate.style = "\n".join(s for s in (program.style, written.style) if s)
        _mine, broke, _errors = await tried(candidate, [])
        if broke:
            logger.info("a finishing mend broke %d check(s); not kept", len(broke))
            continue
        await asyncio.to_thread(candidate.write, scratch)
        after = await what_is_unfinished(scratch, browser=browser)
        if after.count() < now.count():
            program, now = candidate, after
            logger.info("finishing: %d left unfinished", now.count())
    from core.rebuilding.her_build_writes import governed

    await asyncio.to_thread(governed, "delete_file", scratch)
    return program, now

