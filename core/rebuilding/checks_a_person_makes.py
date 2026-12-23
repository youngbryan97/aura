"""What a person would do to see that a feature works, written down before the code, and done to the code.

A feature of a program is known by what using it shows: select a word, press
Bold, and the word is bold. A check is that, as typed data: steps a person
takes (click a control by its name, type, press keys, select some text, fill a
field) and what they would then see (some text, a style on some text, an
element of some kind, a file saved, a dialog). Nothing in a check names code;
it can be written from a description of the program alone, before any of it
exists, and run against whatever is built.

A check that holds before the feature exists checks nothing, so a check is
only kept if it fails on the empty frame (``holds_on_nothing``).

Run in a real browser page, one fresh page per check, so one check's
leftovers cannot make another pass.
"""
from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator
from core.runtime.lockdep import checked_semaphore
from core.runtime.page_gateway import get_page_gateway, page_script

#: One of the checks' own finders, named by the call (find, label, ...), run on what it looks for.
_MARK = page_script("([how, t]) => window.__checks[how](t)")

logger = logging.getLogger("Rebuilding.Checks")

__all__ = ["Check", "CheckRun", "Expectation", "Step", "run_checks"]

#: How long the page is given after a step to answer it, in ms.
SETTLE_MS = 120

#: How many checks run at once, each in its own page.
SIDE_BY_SIDE = 4

#: The longest one check may take, in seconds.
CHECK_S = 20.0


def _as_text(value: object) -> object:
    """A number or a yes/no where words are meant is those words: a wait of 500 is "500"."""
    if value is None:
        return ""
    return str(value).lower() if isinstance(value, bool) else str(value) if isinstance(value, (int, float)) else value


class Step(BaseModel):
    do: Literal["click", "type", "press", "select_text", "select_all", "fill", "choose", "wait", "click_text", "give_file"]
    target: str = Field(default="", max_length=200)
    value: str = Field(default="", max_length=600)

    _text = field_validator("target", "value", mode="before")(_as_text)


class Expectation(BaseModel):
    see: Literal[
        "text", "no_text", "style", "element", "count", "download", "dialog", "value", "printed",
        "text_after_reopen", "name", "moving", "watched",
    ]
    target: str = Field(default="", max_length=200)
    property: str = Field(default="", max_length=60)
    value: str = Field(default="", max_length=600)

    _text = field_validator("target", "property", "value", mode="before")(_as_text)


class Check(BaseModel):
    feature: str = Field(max_length=120)
    rule: str = Field(default="", max_length=300, description="the one rule of the feature this check tests, as it is written or known of the program")
    steps: list[Step] = Field(default_factory=list, max_length=14)
    expect: list[Expectation] = Field(default_factory=list, min_length=1, max_length=5)

    def said(self) -> str:
        """The check in a person's words, for the record and for the model."""
        steps = "; ".join(f"{s.do} {s.target!r}" + (f" {s.value!r}" if s.value else "") for s in self.steps)
        seen = "; ".join(f"{e.see} {e.target!r}" + (f" {e.property}" if e.property else "") + (f" = {e.value!r}" if e.value else "") for e in self.expect)
        return (f"[{self.rule}] " if self.rule else "") + f"{steps} -> expect {seen}"


@dataclass
class CheckRun:
    """What doing one check showed."""

    check: Check
    held: bool
    why: str = ""
    errors: list[str] = field(default_factory=list)


#: In the page: finding things the way a person names them, selecting text,
#: and reading styles the way they show.
_HELPERS = page_script(r"""
window.__checks = (() => {
  const norm = (s) => String(s || "").replace(/\s+/g, " ").trim().toLowerCase();
  const visible = (el) => { const r = el.getBoundingClientRect(); const s = getComputedStyle(el);
    return r.width > 0 && r.height > 0 && s.visibility !== "hidden" && s.display !== "none"; };
  const names = (el) => [el.getAttribute("aria-label"), el.getAttribute("title"), el.getAttribute("placeholder"),
    el.getAttribute("name"), el.getAttribute("data-command"), el.innerText, el.value].map(norm).filter(Boolean)
    .map((n) => n.replace(/\s*\(([⌘^]|ctrl)[^)]*\)$/, ""));
  const CONTROLS = "button, [role=menuitem], [role=button], [role=tab], [role=option], a, summary, input[type=button], input[type=submit], [data-command], [onclick]";
  const FIELDS = "input, textarea, select, [contenteditable=true]";
  function find(target, selector) {
    const want = norm(target);
    if (!want) return null;
    const dialog = [...document.querySelectorAll("[role=dialog]")].filter(visible).pop();
    const roots = dialog ? [dialog, document] : [document];
    for (const root of roots) {
      const all = [...root.querySelectorAll(selector)];
      for (const how of [(n) => n === want, (n) => n.startsWith(want), (n) => n.includes(want)]) {
        const hit = all.filter((el) => names(el).some(how));
        const shown = hit.filter(visible);
        if (shown.length) return shown[0];
        if (hit.length) return hit[0];
      }
    }
    return null;
  }
  function fieldFor(target) {
    const want = norm(target);
    const dialog = [...document.querySelectorAll("[role=dialog]")].filter(visible).pop();
    for (const root of dialog ? [dialog, document] : [document]) {
      for (const label of root.querySelectorAll("label")) {
        if (!norm(label.innerText).includes(want)) continue;
        const el = label.control || label.querySelector(FIELDS);
        if (el) return el;
      }
      const el = find(target, FIELDS);
      if (el) return el;
    }
    return null;
  }
  // A click on something that is not a control: "the page", "the canvas", "the
  // first cell". An element of the work area that names it (its label, title,
  // class, id or role), else the place the work is done.
  function inTheWork(target) {
    const want = norm(target).replace(/^the\s+/, "");
    const work = document.querySelector("#app-work") || document.body;
    const all = [work, ...work.querySelectorAll("*")].filter(visible);
    const said = (el) => [el.getAttribute("aria-label"), el.getAttribute("title"), el.getAttribute("role"), el.id,
      typeof el.className === "string" ? el.className : "", el.tagName].map(norm).join(" ");
    const hit = all.find((el) => said(el).split(/[\s_-]+/).includes(want)) || all.find((el) => said(el).includes(want));
    if (hit) return hit;
    if (/^(page|document|editor|text|work ?area|canvas|board|sheet|area|body|paper|writing area)$/.test(want)) return editable();
    return null;
  }
  function mark(el) { if (!el) return null; const id = "c" + Math.random().toString(36).slice(2); el.setAttribute("data-check", id); return id; }
  function opener(el) {
    if (!el || visible(el)) return null;
    for (let up = el.parentElement; up; up = up.parentElement) {
      const button = [...up.querySelectorAll(":scope > [aria-haspopup], :scope > summary, :scope > button")]
        .find((b) => b !== el && !b.contains(el) && visible(b));
      if (button) return mark(button);
    }
    return null;
  }
  function editable() {
    const work = document.querySelector("#app-work") || document.body;
    const active = document.activeElement;
    if (active && active !== document.body && (active.isContentEditable || /^(INPUT|TEXTAREA)$/.test(active.tagName))) return active;
    return work.querySelector("[contenteditable=true], [contenteditable=''], textarea, input:not([type=hidden])") || work;
  }
  function textNodes(root) {
    const out = []; const walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    while (walk.nextNode()) out.push(walk.currentNode);
    return out;
  }
  function selectText(target) {
    const work = document.querySelector("#app-work") || document.body;
    const nodes = textNodes(work);
    let all = ""; const starts = [];
    for (const n of nodes) { starts.push(all.length); all += n.nodeValue; }
    const at = all.indexOf(target);
    if (at < 0) return false;
    const locate = (offset) => { for (let i = nodes.length - 1; i >= 0; i--) if (starts[i] <= offset) return [nodes[i], offset - starts[i]]; return [nodes[0], 0]; };
    const [a, ao] = locate(at); const [b, bo] = locate(at + target.length);
    const host = a.parentElement && a.parentElement.closest("[contenteditable=true], [contenteditable='']");
    if (host) host.focus();
    const range = document.createRange(); range.setStart(a, ao); range.setEnd(b, bo);
    const s = getSelection(); s.removeAllRanges(); s.addRange(range);
    document.dispatchEvent(new Event("selectionchange"));
    return true;
  }
  function holding(target) {
    const work = document.querySelector("#app-work") || document.body;
    let best = null;
    for (const el of work.querySelectorAll("*")) if (el.textContent.includes(target)) best = el;
    if (best) return best;
    for (const n of textNodes(work)) if (n.nodeValue.includes(target)) return n.parentElement;
    return null;
  }
  const toRgb = (c) => { const el = document.createElement("span"); el.style.color = c; document.body.append(el);
    const v = getComputedStyle(el).color; el.remove(); return v; };
  // rgb() is in channels to 255, and color(srgb ...), what a mix of two colours is computed as, in channels to 1.
  const rgb = (c) => { const said = String(c), to = /^color\(/.test(said) ? 255 : 1;
    return (said.replace(/^color\(\s*srgb/, "").match(/[\d.]+(e-?\d+)?/g) || []).slice(0, 3).map((x) => Number(x) * to); };
  const near = (a, b) => { const x = rgb(a), y = rgb(b); return x.length === 3 && y.length === 3 && x.every((v, i) => Math.abs(v - y[i]) <= 24); };
  function upward(el, fn) { for (let e = el; e && e !== document.body; e = e.parentElement) { const v = fn(e, getComputedStyle(e)); if (v) return v; } return null; }
  function style(target, property, value) {
    const el = holding(target);
    if (!el) return [false, `no text ${JSON.stringify(target)} to look at`];
    const prop = norm(property).replace(/[A-Z]/g, (c) => "-" + c.toLowerCase());
    const want = norm(value);
    const s = getComputedStyle(el);
    if (prop === "font-weight") { const w = Number(s.fontWeight) || (s.fontWeight === "bold" ? 700 : 400);
      const bold = w >= 600; return [want === "bold" || Number(want) >= 600 ? bold : !bold, `font-weight ${s.fontWeight}`]; }
    if (prop.startsWith("text-decoration")) { const line = upward(el, (e, st) => (st.textDecorationLine || "").includes(want) ? st.textDecorationLine : null);
      return [want === "none" ? !upward(el, (e, st) => st.textDecorationLine !== "none" ? 1 : null) : !!line, `text-decoration ${line || s.textDecorationLine}`]; }
    if (prop === "color") return [near(s.color, toRgb(value)), `color ${s.color}`];
    if (prop === "background-color" || prop === "background") { const bg = upward(el, (e, st) => rgb(st.backgroundColor).length === 3 && !/^rgba\(.*,\s*0\)$/.test(st.backgroundColor) && st.backgroundColor !== "transparent" ? st.backgroundColor : null);
      return [!!bg && near(bg, toRgb(value)), `background ${bg || "none"}`]; }
    if (prop === "font-size") { const px = parseFloat(s.fontSize); const n = parseFloat(value);
      const ok = /pt$/.test(want) ? Math.abs(px - n * 4 / 3) <= 1.5 : /px$/.test(want) ? Math.abs(px - n) <= 1.5 : Math.abs(px - n) <= 1.5 || Math.abs(px - n * 4 / 3) <= 1.5;
      return [ok, `font-size ${s.fontSize}`]; }
    if (prop === "font-family") return [norm(s.fontFamily).includes(want.split(",")[0].replace(/["']/g, "")), `font-family ${s.fontFamily}`];
    if (prop === "text-align") { const a = upward(el, (e, st) => st.display !== "inline" ? st.textAlign : null) || s.textAlign;
      const n = (x) => x.replace("start", "left").replace("end", "right").replace("-webkit-", "");
      return [n(norm(a)) === n(want), `text-align ${a}`]; }
    if (prop === "vertical-align") { const v = upward(el, (e, st) => st.verticalAlign !== "baseline" ? st.verticalAlign : null) || "baseline";
      return [norm(v).includes(want), `vertical-align ${v}`]; }
    const got = upward(el, (e, st) => st.getPropertyValue(prop) && norm(st.getPropertyValue(prop)).includes(want) ? st.getPropertyValue(prop) : null);
    return [!!got, `${prop} ${got || s.getPropertyValue(prop)}`];
  }
  function count(selector) { const work = document.querySelector("#app-work") || document;
    try { return work.querySelectorAll(selector).length; } catch (e) { return -1; } }
  function bodyText() { return norm([...document.body.querySelectorAll("#app-work, #app-side, #app-status, [role=dialog], #app-notice, #app-title")]
    .map((el) => el.innerText + " " + [...el.querySelectorAll("input, textarea")].map((i) => i.value).join(" ")).join(" ")); }
  return { find: (t) => mark(find(t, CONTROLS) || inTheWork(t)), field: (t) => mark(fieldFor(t)), opener: (id) => opener(document.querySelector(`[data-check='${id}']`)),
    editable: () => mark(editable()), selectText, style, count, bodyText, norm,
    dialog: (t) => [...document.querySelectorAll("[role=dialog]")].filter(visible).some((d) => norm(d.getAttribute("aria-label") + " " + d.innerText).includes(norm(t))),
    passing: () => [...document.querySelectorAll("[role=dialog], #app-notice.shown, [role=alert]")].filter(visible)
      .map((d) => norm((d.getAttribute("aria-label") || "") + " " + d.innerText)) };
})();
""")

_KEY_NAMES = {"mod": "ControlOrMeta", "ctrl": "ControlOrMeta", "control": "ControlOrMeta", "cmd": "ControlOrMeta",
              "command": "ControlOrMeta", "meta": "ControlOrMeta", "alt": "Alt", "option": "Alt", "shift": "Shift",
              "enter": "Enter", "return": "Enter", "esc": "Escape", "escape": "Escape", "tab": "Tab", "del": "Delete",
              "delete": "Delete", "backspace": "Backspace", "space": "Space", "up": "ArrowUp", "down": "ArrowDown",
              "left": "ArrowLeft", "right": "ArrowRight", "home": "Home", "end": "End"}


def _keys(said: str) -> str:
    """'Ctrl+B' / 'Cmd+Shift+z' as the browser names keys."""
    parts = [p.strip() for p in re.split(r"\s*\+\s*", str(said).strip()) if p.strip()]
    named = [_KEY_NAMES.get(p.lower(), p.upper() if len(p) == 1 and p.isalpha() else p) for p in parts]
    if len(named) > 1 and len(named[-1]) == 1:
        named[-1] = named[-1].lower()
    return "+".join(named)


class _Doing:
    """One check done on one page."""

    def __init__(self, page: Any, check: Check, *, typing_ms: int = 4) -> None:
        self.page = page
        self.check = check
        #: Between keys as text is typed: quick for a check, a person's pace where someone is watching.
        self.typing_ms = typing_ms
        self.downloads: list[tuple[str, str]] = []
        #: The same files as they are, to be opened again.
        self.files: list[tuple[str, bytes]] = []
        #: The file to pick when the program asks for one: the words of it, or a file as it is.
        self.to_give: tuple[str, str | bytes] | None = None
        #: What dialogs and notices said while the steps were done. A dialog a
        #: person opened and then closed with its own button, and a notice that
        #: faded, were seen: "Save As opens" holds after Save is pressed in it.
        self.passing: list[str] = []
        page.on("download", lambda d: asyncio.ensure_future(self._saved(d)))
        page.on("filechooser", lambda chooser: asyncio.ensure_future(self._give(chooser)))

    async def _give(self, chooser: Any) -> None:
        """The file a person picks when the program asks for one: the one the check said to give."""
        if self.to_give is None:
            return
        name, held = self.to_give
        kind, data = ("application/octet-stream", held) if isinstance(held, bytes) else await asyncio.to_thread(a_file_of_its_kind, name, held)
        try:
            await chooser.set_files({"name": name, "mimeType": kind, "buffer": data})
        except Exception as why:  # noqa: BLE001 - a page closed before its chooser was answered asks for nothing now
            logger.debug("a file chooser went unanswered: %s", why)

    async def _saved(self, download: Any) -> None:
        try:
            path = await download.path()
            data = await asyncio.to_thread(Path(path).read_bytes) if path else b""
            self.files.append((download.suggested_filename, data))
            text = _what_a_file_says(data)
        except Exception as why:  # noqa: BLE001 - a download that cannot be read is still a download
            text = f"(unreadable: {why})"
        self.downloads.append((download.suggested_filename, text))

    async def _mark(self, how: str, target: str) -> Any:
        found = await get_page_gateway().read(self.page, _MARK, [how, target])
        if not found:
            return None
        if how == "find":
            opener = await get_page_gateway().read(self.page, page_script("(id) => window.__checks.opener(id)"), found)
            if opener:
                await get_page_gateway().click(self.page, f"[data-check='{opener}']", source="checks_a_person_makes.mark", timeout=2000)
        return self.page.locator(f"[data-check='{found}']")

    async def step(self, step: Step) -> str:
        """Do one step; what went wrong, or ''."""
        page, target, value = self.page, step.target, step.value
        if step.do == "click":
            control = await self._mark("find", target)
            if control is None:
                return f"there is no control named {target!r}"
            await control.click(timeout=3000)
        elif step.do in ("type", "select_all"):
            if not await get_page_gateway().read(page, page_script("document.activeElement && document.activeElement !== document.body && (document.activeElement.isContentEditable || /^(INPUT|TEXTAREA)$/.test(document.activeElement.tagName))")):
                place = await self._mark("editable", "")
                if place is not None:
                    await place.click(timeout=3000)
            if step.do == "select_all":
                await get_page_gateway().press(page.keyboard, "ControlOrMeta+a", source="checks_a_person_makes.step")
            else:
                for n, line in enumerate((value or target).split("\n")):
                    if n:
                        await get_page_gateway().press(page.keyboard, "Enter", source="checks_a_person_makes.step")
                    if line:
                        await get_page_gateway().type_text(page.keyboard, line, source="checks_a_person_makes.step", delay=self.typing_ms)
        elif step.do == "press":
            await get_page_gateway().press(page.keyboard, _keys(value or target), source="checks_a_person_makes.step")
        elif step.do in ("select_text", "click_text"):
            if not await get_page_gateway().read(page, page_script("(t) => window.__checks.selectText(t)"), target or value):
                return f"there is no text {target or value!r} to select"
            if step.do == "click_text":
                await get_page_gateway().read(page, page_script("() => getSelection().collapseToEnd()"))
        elif step.do in ("fill", "choose"):
            box = await self._mark("field", target)
            if box is None:
                return f"there is no field named {target!r}"
            tag = await box.evaluate("(el) => el.tagName + ':' + (el.type || '')")
            if tag.startswith("SELECT"):
                offered = await box.evaluate("(el) => [...el.options].map((o) => [o.value, o.text])")
                closest = the_option_meant(offered, value)
                if closest is None:
                    return f"the list {target!r} has no {value!r} in it"
                await get_page_gateway().select_option(box, value=closest, timeout=2000, source="checks_a_person_makes.step")
            elif tag.endswith(":checkbox") or tag.endswith(":radio"):
                await box.set_checked(value.lower() not in ("false", "no", "off", "0"), timeout=2000)
            else:
                await box.fill(value, timeout=2000)
                await box.dispatch_event("change")
        elif step.do == "give_file":
            self.to_give = (target or "document.txt", value)
        elif step.do == "wait":
            await page.wait_for_timeout(min(3000, int(float(value or 300))))
        await page.wait_for_timeout(SETTLE_MS)
        return ""

    async def _how_many(self, selector: str, *, anywhere: bool) -> tuple[int, str]:
        """How many elements ``selector`` names in the work area; for one that is just there, in the whole window.

        A selector is taken as its writer meant it, CSS or the browser driver's
        own (``button:has-text('B')``), and a control that is there is there
        whether it sits on the page or on the toolbar. LIVE 2026-10-05 Bold
        was left out of a program whose Bold button worked, its check naming
        the button in a form only the driver reads, and looking on the page alone.
        """
        found = int(await get_page_gateway().read(self.page, page_script("(s) => window.__checks.count(s)"), selector))
        if found > 0 or (found == 0 and not anywhere):
            return found, "the work area"
        try:
            scope = self.page if anywhere else self.page.locator("#app-work")
            return await scope.locator(selector).count(), "the window" if anywhere else "the work area"
        except Exception:  # noqa: BLE001 - a selector neither CSS nor the driver reads
            return found, "the work area"

    async def sees(self, expectation: Expectation, reopen: Any) -> tuple[bool, str]:
        page, e = self.page, expectation
        if e.see in ("text", "no_text"):
            shown = await get_page_gateway().read(page, page_script("window.__checks.bodyText()"))
            want = " ".join((e.target or e.value).lower().split())
            # A message that came and went (a notice, a dialog) was shown.
            there = want in shown or (e.see == "text" and any(want in said for said in self.passing))
            return (there if e.see == "text" else not there), f"the page shows {shown[:200]!r}"
        if e.see == "style":
            held, said = await get_page_gateway().read(page, page_script("([t, p, v]) => window.__checks.style(t, p, v)"), [e.target, e.property, e.value])
            return bool(held), said
        if e.see in ("element", "count"):
            found, where = await self._how_many(e.target, anywhere=e.see == "element")
            if found < 0:
                return False, f"{e.target!r} names no kind of element"
            if e.see == "element":
                return found > 0, f"{found} {e.target!r} in {where}"
            wanted = int(re.sub(r"\D", "", e.value) or 0)
            return (found >= wanted if e.value.strip().startswith(">") else found == wanted), f"{found} {e.target!r} in {where}"
        if e.see == "download":
            await page.wait_for_timeout(400)
            for name, text in self.downloads:
                if (not e.value or name.lower().endswith(e.value.lower().lstrip("*")) or e.value.lower() in name.lower()) and (
                    not e.target or e.target.lower() in text.lower()
                ):
                    return True, f"saved {name}"
            return False, f"saved {[n for n, _ in self.downloads] or 'nothing'}"
        if e.see == "dialog":
            want = " ".join(str(e.target or e.value).lower().split())
            if await get_page_gateway().read(page, page_script("(t) => window.__checks.dialog(t)"), e.target or e.value) or any(want in said for said in self.passing):
                return True, "a dialog saying it was seen"
            return False, f"dialogs seen: {self.passing[-3:] or 'none'}"
        if e.see == "value":
            box = await self._mark("field", e.target)
            if box is None:
                return False, f"there is no field named {e.target!r}"
            got = await box.evaluate("(el) => el.type === 'checkbox' ? String(el.checked) : el.value")
            return str(got).strip().lower() == e.value.strip().lower(), f"{e.target} is {got!r}"
        if e.see == "printed":
            return bool(await get_page_gateway().read(page, page_script("window.__appPrinted"))), "print was asked for"
        if e.see == "name":
            got = await get_page_gateway().read(page, page_script("app.name"))
            return str(got).strip().lower() == e.value.strip().lower(), f"the document is named {got!r}"
        if e.see == "moving":
            first = await _a_picture_of(page, e.target)
            await page.wait_for_timeout(600)
            second = await _a_picture_of(page, e.target)
            return bool(first) and first != second, "the picture changed" if first != second else "the picture stood still"
        if e.see == "watched":
            # A game's behaviour, watched the way she watches any game
            # (core/self_modification/watching_a_program_run.py): the keys move
            # what is hers as they are named ("controls"), things turn back off
            # her ("went through"), a miss counts for the right side
            # ("credited"), nothing escapes ("escaped"), the other side acts ("idle").
            from core.self_modification.watching_a_program_run import what_it_does

            words = str(await get_page_gateway().read(page, page_script("document.body.innerText")) or "")
            keys = [k for k in ("up", "down", "left", "right", "space") if k in words.lower()] or ["up", "down", "left", "right"]
            seen = await what_it_does(page, page.url, words=words, keys=keys, seconds=8.0)
            wanted = e.target.strip().lower() or "controls"
            return wanted in seen.right, f"watched it play: right {sorted(seen.right)}, wrong {seen.findings}"
        if e.see == "text_after_reopen":
            await reopen()
            shown = await get_page_gateway().read(page, page_script("window.__checks.bodyText()"))
            want = " ".join((e.target or e.value).lower().split())
            return want in shown, f"after reopening the page shows {shown[:200]!r}"
        return False, f"cannot look for {e.see}"


async def _a_picture_of(page: Any, target: str) -> str:
    """What ``target`` (else the largest canvas, else the work area) shows now, as a picture's bytes in text."""
    shown = await get_page_gateway().read(page, page_script("""(t) => { let el = null; try { el = t ? document.querySelector(t) : null; } catch (e) { el = null; }
          if (!el) { let area = 0; for (const c of document.querySelectorAll('canvas')) { const r = c.getBoundingClientRect();
            if (r.width * r.height > area) { area = r.width * r.height; el = c; } } }
          if (el && el.tagName === 'CANVAS') { try { return el.toDataURL('image/png'); } catch (e) { return ''; } }
          return ''; }"""), target)
    if shown:
        return str(shown)
    place = page.locator(target or "#app-work").first
    return (await place.screenshot(timeout=3000)).hex() if await place.count() else ""


def _time_for(check: Check) -> float:
    """How long a check may take: watching a game play is most of a minute."""
    return CHECK_S + 45.0 * sum(1 for e in check.expect if e.see == "watched")


async def _one(context: Any, url: str, check: Check) -> CheckRun:
    page = await context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda why: errors.append(str(why)[:200]))
    try:
        await get_page_gateway().go_to(page, url, source="checks_a_person_makes.one")
        await get_page_gateway().read(page, _HELPERS)
        doing = _Doing(page, check)
        # The file a check gives is ready before it starts, as a person has
        # it ready: "click Open, then give report.docx" opens the chooser on
        # the click, before the giving step is reached.
        giving = next((s for s in check.steps if s.do == "give_file"), None)
        if giving is not None:
            doing.to_give = (giving.target or "document.txt", giving.value)

        async def reopen() -> None:
            await page.reload()
            await get_page_gateway().read(page, _HELPERS)

        for step in check.steps:
            wrong = await doing.step(step)
            if wrong:
                return CheckRun(check, False, f"at {step.do} {step.target or step.value!r}: {wrong}", errors)
            doing.passing.extend(await get_page_gateway().read(page, page_script("window.__checks.passing()")))
        for expectation in check.expect:
            held, said = await doing.sees(expectation, reopen)
            if not held:
                return CheckRun(check, False, f"expected {expectation.see} {expectation.target or expectation.value!r}: {said}", errors)
        return CheckRun(check, True, "", errors)
    except Exception as why:  # noqa: BLE001 - a check the page breaks is a check that did not hold
        return CheckRun(check, False, f"{type(why).__name__}: {str(why)[:200]}", errors)
    finally:
        await page.close()


async def run_checks(path: str | Path, checks: list[Check], *, browser: Any = None) -> list[CheckRun]:
    """Do each check on a fresh page of the program at ``path``, several side by side."""
    if not checks:
        return []
    url = await asyncio.to_thread(lambda: Path(path).resolve().as_uri())
    owned = None
    if browser is None:
        from playwright.async_api import async_playwright

        owned = await async_playwright().start()
        browser = await owned.chromium.launch(headless=True)
    try:
        context = await browser.new_context(accept_downloads=True, viewport={"width": 1280, "height": 860})
        # Bounded by the work it gates: every check has its own limit, so a
        # slot comes free within that limit once per round of SIDE_BY_SIDE.
        rounds = -(-len(checks) // SIDE_BY_SIDE)
        gate = checked_semaphore(
            "checks_a_person_makes.side_by_side", SIDE_BY_SIDE,
            budget_s=rounds * max((_time_for(c) for c in checks), default=0.0) + 30.0,
        )

        async def bounded(check: Check) -> CheckRun:
            async with gate:
                try:
                    return await asyncio.wait_for(_one(context, url, check), timeout=_time_for(check))
                except TimeoutError:
                    return CheckRun(check, False, f"took longer than {_time_for(check):.0f}s")

        try:
            return list(await asyncio.gather(*(bounded(c) for c in checks)))
        finally:
            await context.close()
    finally:
        if owned is not None:
            await browser.close()
            await owned.stop()


def the_option_meant(offered: list[list[str]], wanted: str) -> str | None:
    """The value of the option in a list a person means by ``wanted``: by its shown name or value, else the one sharing most words.

    A person after "Word (.docx)" in a list that says "Word Document (.docx)"
    takes that one. LIVE 2026-10-05 an export check failed on exactly that,
    and a working export was left out of the program for it.
    """
    import re

    def words(text: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", str(text or "").lower()))

    wanted_text = str(wanted or "").strip().lower()
    for value, text in offered:
        if wanted_text in (str(text).strip().lower(), str(value).strip().lower()):
            return str(value)
    want = words(wanted)
    scored = [(len(want & (words(text) | words(value))), str(value)) for value, text in offered]
    best = max(scored, default=(0, ""))
    # More than half of what was asked for, and in that one option alone.
    meant = best[0] * 2 > len(want) and [n for n, _v in scored].count(best[0]) == 1
    return best[1] if meant else None


def _pdf_text(data: bytes) -> str:
    """The words a PDF shows: the strings its pages draw, in order, a line of them to each shown line."""
    import zlib

    streams = []
    for match in re.finditer(rb"<<(.*?)>>\s*stream\r?\n(.*?)\r?\nendstream", data, re.S):
        body = match.group(2)
        if b"/FlateDecode" in match.group(1):
            try:
                body = zlib.decompress(body)
            except zlib.error:
                continue
        streams.append(body)
    shown: list[str] = []
    for body in streams:
        for line in re.findall(rb"\(((?:\\.|[^\\)])*)\)\s*Tj", body, re.S):
            text = re.sub(rb"\\([0-7]{1,3})", lambda m: bytes([int(m.group(1), 8) & 0xFF]), line)
            text = re.sub(rb"\\(.)", rb"\1", text)
            shown.append(text.decode("cp1252", "replace"))
    return " ".join(shown)


def _what_a_file_says(data: bytes) -> str:
    """The text a saved file holds, as a person opening it would read it: a zipped document (.docx, .odt) by its own words, a PDF by what it shows."""
    import io
    import zipfile

    if data[:5] == b"%PDF-":
        return " ".join(_pdf_text(data).split())[:400_000]

    if data[:4] == b"PK\x03\x04":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                said = [re.sub(r"<[^>]+>", " ", archive.read(name).decode("utf-8", "ignore"))
                        for name in archive.namelist() if name.endswith(".xml")]
            return " ".join(" ".join(said).split())[:400_000]
        # not a failure: a document that does not open as one is read as its bytes, below
        except (zipfile.BadZipFile, OSError, ValueError):
            pass
    return data[:400_000].decode("utf-8", "ignore")


def a_file_of_its_kind(name: str, text: str) -> tuple[str, bytes]:
    """A file named ``name`` holding ``text``, made as the kind its name says, as a person's file of that name is:
    a .docx a word processor wrote, an .odt, an .rtf, else the text itself. LIVE 2026-10-05 a check gave a
    program plain text named test.docx, and the program, rightly, could not open it."""
    import io
    import zipfile

    lowered = name.lower()
    if re.search(r"\.(png|jpe?g|gif|webp)$", lowered):
        # A picture is a picture: a small one, drawn, whatever its name says it shows.
        return "image/png", _a_picture()
    if lowered.endswith(".docx"):
        try:
            import docx

            document = docx.Document()
            for line in text.split("\n"):
                document.add_paragraph(line)
            held = io.BytesIO()
            document.save(held)
            return "application/vnd.openxmlformats-officedocument.wordprocessingml.document", held.getvalue()
        # not a failure: without the library the next format is tried
        except ImportError:
            pass
    if lowered.endswith(".odt"):
        held = io.BytesIO()
        paras = "".join(f"<text:p>{_xml(line)}</text:p>" for line in text.split("\n"))
        with zipfile.ZipFile(held, "w") as archive:
            archive.writestr(zipfile.ZipInfo("mimetype"), "application/vnd.oasis.opendocument.text")
            archive.writestr("META-INF/manifest.xml", '<?xml version="1.0" encoding="UTF-8"?><manifest:manifest xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0">'
                             '<manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/></manifest:manifest>')
            archive.writestr("content.xml", '<?xml version="1.0" encoding="UTF-8"?><office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
                             f'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><office:body><office:text>{paras}</office:text></office:body></office:document-content>')
        return "application/vnd.oasis.opendocument.text", held.getvalue()
    if lowered.endswith(".rtf"):
        body = "\\par\n".join(line.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}") for line in text.split("\n"))
        return "application/rtf", ("{\\rtf1\\ansi " + body + "}").encode("utf-8")
    if lowered.endswith((".html", ".htm")):
        return "text/html", text.encode("utf-8")
    return "text/plain", text.encode("utf-8")


def _xml(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _a_picture(wide: int = 48, high: int = 32) -> bytes:
    """A small PNG of a blue sky over green ground."""
    import struct
    import zlib

    rows = b"".join(b"\x00" + (b"\x4f\x8f\xd8" if y < high * 2 // 3 else b"\x5a\xa0\x4a") * wide for y in range(high))
    chunk = lambda kind, body: struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)  # noqa: E731
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", wide, high, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
