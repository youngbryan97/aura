"""A program used on its own page as a person uses it: each control looked at where it is drawn, each field typed into a key at
a time, and each button pressed with the mouse, as it opens and in what each of its buttons opens.

What can be measured of a program's state and of what it shows is checked in its frame (core/making/frame.js). This is what
only its page shows: a control that a click never reaches because something is drawn over it, keys that go somewhere other
than the field they were typed into, a field that does not keep what was typed, and what the page raises or says as it is used.
Her apps open in WebKit (core/rebuilding/a_mac_app_shell.swift), and are used in WebKit (``a_webkit``) as well as in the
browser she tries them in.

What a page raises is what it raises uncaught, and what it logs as an error: a frame that catches what its program raises, so
that the page goes on, logs it (core/making/frame.js, ``problem``). LIVE 6 December 2026 a reading shelf of hers broke as it
opened, in both engines, on a picture its view painted, and every check of it held: its checks never paint, and the page
raised nothing uncaught.

Bryan, 6 December 2026: "boundaries. and things actually showing up/acting reliably and not breaking in app".
"""
from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from core.runtime.page_gateway import get_page_gateway, page_script

logger = logging.getLogger("Rebuilding.UsedAsAPerson")

__all__ = ["Used", "a_webkit", "used_as_a_person"]

#: What is typed into a field, a key at a time, by the kind of field: a number below nought, a part of one, a large one; words
#: with two spaces together and one at the end, a long run of letters, letters beyond the English alphabet. The last of each is
#: an ordinary thing to put in, and it is what each field holds when the buttons are pressed.
TYPED = {
    "number": ("-1", "0.5", "250", "12"),
    "text": ("two  words ", "x" * 60, "Zoë Ångström"),
    "email": ("lea@example.test ", "a" * 54 + "@example.test", "lea@example.test"),
    "url": ("https://example.test/a ", "https://example.test/" + "x" * 60, "https://example.test/"),
}

#: The kinds of field that are typed into.
_TYPED_INTO = {"text", "search", "number", "textarea", "email", "url", ""}

#: How many of its buttons are tried as what opens something, and how many are pressed in each thing opened.
OPENERS = PRESSES = 8

#: The time a press or a key is given before what the page shows is read, in milliseconds.
SETTLE_MS = 40

#: The words a page shows where a program put in something it did not mean to (core/making/frame.js, ``shownAt``).
_ODD = r"\b(undefined|NaN|Infinity|Invalid Date)\b|\[object Object\]"

_SOURCE = "used_as_a_person_uses_it"

# Every control shown and not greyed out, with whether a click at its middle reaches it. A control behind a dialog that holds
# the page is meant to be out of reach.
_CONTROLS = page_script(r"""
() => {
  const shown = (el) => { const r = el.getBoundingClientRect(), s = getComputedStyle(el); return r.width > 1 && r.height > 1 && s.visibility !== 'hidden' && s.display !== 'none'; };
  const name = (el) => (el.getAttribute('aria-label') || (el.labels && el.labels[0] && el.labels[0].innerText) || el.innerText || el.getAttribute('placeholder') || el.getAttribute('title') || '').replace(/\s+/g, ' ').trim().slice(0, 40);
  const modal = [...document.querySelectorAll('[aria-modal=true], .scrim')].filter(shown).pop();
  return [...document.querySelectorAll('button, input, select, textarea')].filter((el) => shown(el) && !el.disabled && el.type !== 'hidden').map((el, i) => {
    el.dataset.usedAt = String(i); el.scrollIntoView({ block: 'center', inline: 'center' });
    const r = el.getBoundingClientRect(), hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
    const reached = !!hit && (hit === el || el.contains(hit) || (!!el.labels && [...el.labels].some((l) => l.contains(hit))));
    const over = reached || !hit ? '' : (hit.getAttribute('aria-label') || hit.innerText || hit.getAttribute('class') || hit.tagName).toString().replace(/\s+/g, ' ').trim().slice(0, 40);
    return { at: i, tag: el.tagName.toLowerCase(), type: el.tagName === 'TEXTAREA' ? 'textarea' : (el.getAttribute('type') || '').toLowerCase(), name: name(el) || el.tagName.toLowerCase(),
             reached, over, behind: !!modal && !modal.contains(el), most: el.maxLength > 0 ? el.maxLength : null };
  });
}
""")

_WHAT_IT_HOLDS = page_script("""
([at, text]) => { const el = document.querySelector(`[data-used-at="${at}"]`), now = document.activeElement;
  let expected = text, comparable = el ? el.value : null;
  if (el) {
    const reference = document.createElement(el.localName);
    if (el.localName === 'input') reference.type = el.type;
    reference.value = text;
    expected = reference.value;
    reference.value = el.value;
    comparable = reference.value;
  }
  return { there: !!el && el.isConnected, value: el ? el.value : null, comparable, expected, kept: now === el,
           now: now && now !== document.body ? (now.getAttribute('aria-label') || now.innerText || now.tagName).toString().replace(/\\s+/g, ' ').trim().slice(0, 40) : 'nothing' }; }
""")

_WHAT_IT_SAYS = page_script("""
(odd) => { const said = document.body.innerText, found = new RegExp(odd).exec(said);
  return [found ? `it shows ${found[0]} in “${said.slice(Math.max(0, found.index - 40), found.index + 30).replace(/\\s+/g, ' ').trim()}”` : '',
          document.documentElement.scrollWidth > innerWidth + 2 ? `it is ${document.documentElement.scrollWidth} pixels wide in a window of ${innerWidth}` : '']; }
""")

# Two frames drawn, or a fifth of a second where none are: what a page shows is what its first frames draw. LIVE 6 December 2026
# a game hid what was above it until it was begun, once a frame was drawn, and its Pause was looked at before.
_SETTLED = page_script("() => new Promise((done) => { requestAnimationFrame(() => requestAnimationFrame(done)); setTimeout(done, 200); })")

_FORGOTTEN = page_script("() => { try { localStorage.clear(); sessionStorage.clear(); } catch (e) { /* a page with no storage keeps nothing */ } }")


@dataclass
class Used:
    """What using it showed, and how much of it was used."""

    found: list[str] = field(default_factory=list)
    typed: int = 0
    pressed: int = 0
    opened: int = 0
    out_of_time: bool = False

    def how_much(self) -> str:
        return (f"{self.typed} things typed into its fields and {self.pressed} presses, as it opens and in what {self.opened} of its buttons "
                f"open" + (", before the time for it ran out" if self.out_of_time else ""))


def _first_line(exc: BaseException) -> str:
    return (str(exc).splitlines() or [type(exc).__name__])[0][:120]


async def used_as_a_person(page: Any, open_it: Callable[[Any], Awaitable[Any]], *, seconds: float = 30.0) -> Used:
    """Use the program ``open_it`` opens in ``page`` as a person does, for at most about ``seconds``."""
    gateway = get_page_gateway()
    used, raised, refused, opening = Used(), [], set(), set()
    until = time.monotonic() + seconds
    page.on("pageerror", lambda why: raised.append((str(why)[:200], "")))
    page.on("console", lambda message: raised.append((message.text[:200], str((message.location or {}).get("url") or ""))) if message.type == "error" else None)
    # A request the trial refuses (core/making/experiment_browser.py) is logged as an error of the page, and is the trial's.
    page.on("requestfailed", lambda request: refused.add(request.url))

    def tell(said: str) -> None:
        if said not in used.found:
            used.found.append(said)

    async def afresh() -> None:
        await open_it(page)
        await gateway.read(page, _FORGOTTEN, source=_SOURCE)
        raised.clear()
        await open_it(page)
        await gateway.read(page, _SETTLED, source=_SOURCE)

    async def controls() -> list[dict[str, Any]]:
        return list(await gateway.read(page, _CONTROLS, source=_SOURCE))

    async def look(where: str) -> None:
        # What it raises as it opens is told once, as it opens, and not again wherever it is opened.
        own = [said for said, at in raised if (not at or at not in refused) and said not in opening]
        raised.clear()
        if where == "as it opens":
            opening.update(own)
        if own:
            # What it shows as it breaks is what it raised: the odd words of a message are not told again.
            tell(f"{where}, it raised {own[-1].splitlines()[0]}")
        for said in await gateway.read(page, _WHAT_IT_SAYS, _ODD, source=_SOURCE):
            if said and not (own and said.startswith("it shows")):
                tell(f"{where}, {said}")

    def unreached(where: str, shown: list[dict[str, Any]]) -> None:
        for c in shown:
            if not c["reached"] and not c["behind"]:
                tell(f"{where}, “{c['name']}” cannot be used where it is drawn: a click on it reaches “{c['over'] or 'nothing'}”")

    async def press(c: dict[str, Any], where: str) -> bool:
        try:
            await gateway.click(page, f'[data-used-at="{c["at"]}"]', source=_SOURCE, timeout=1500)
        except Exception as exc:  # noqa: BLE001 - a control the mouse cannot press is what pressing it shows
            tell(f"{where}, “{c['name']}” could not be pressed: {_first_line(exc)}")
            return False
        await page.wait_for_timeout(SETTLE_MS)
        await gateway.read(page, _SETTLED, source=_SOURCE)
        return True

    async def opened_by(opener: dict[str, Any] | None) -> str | None:
        await afresh()
        if opener is None:
            return "as it opens"
        now = next((c for c in await controls() if c["name"] == opener["name"] and c["tag"] == "button" and not c["behind"]), None)
        if now is None or not now["reached"] or not await press(now, "as it opens"):
            return None
        return f"after “{opener['name']}”"

    def fields(shown: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [c for c in shown if c["tag"] in {"input", "textarea"} and c["type"] in _TYPED_INTO and not c["behind"]]

    def buttons(shown: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [c for c in shown if c["tag"] == "button" and not c["behind"]]

    await afresh()
    await look("as it opens")
    openers: list[dict[str, Any] | None] = [None, *buttons(await controls())[:OPENERS]]
    for opener in openers:
        if time.monotonic() > until:
            used.out_of_time = True
            break
        if opener is None:
            where = "as it opens"
        else:
            where = await opened_by(opener)
            if where is None:
                continue
            used.opened += 1
            await look(where)
        shown = await controls()
        unreached(where, shown)
        for c in fields(shown):
            for text in TYPED.get(c["type"], TYPED["text"]):
                if time.monotonic() > until:
                    used.out_of_time = True
                    break
                try:
                    await gateway.click(page, f'[data-used-at="{c["at"]}"]', source=_SOURCE, timeout=1500)
                    await gateway.press(page.keyboard, "ControlOrMeta+a", source=_SOURCE)
                    await gateway.press(page.keyboard, "Backspace", source=_SOURCE)
                    await gateway.type_text(page.keyboard, text, source=_SOURCE, delay=8)
                except Exception as exc:  # noqa: BLE001 - a field that cannot be typed into is what typing in it shows
                    tell(f"{where}, “{c['name']}” could not be typed into: {_first_line(exc)}")
                    break
                used.typed += 1
                typed = text[: c["most"]] if c["most"] else text
                got = await gateway.read(page, _WHAT_IT_HOLDS, [c["at"], typed], source=_SOURCE)
                if not got["there"]:
                    tell(f"{where}, typing “{text[:20]}” into “{c['name']}”, the field was drawn again as it was typed in, and the keys went to {got['now']}")
                    break
                holds = (got["comparable"] == got["expected"] if c["type"] != "number"
                         else _same_number(got["value"], got["expected"]))
                if not holds or not got["kept"]:
                    tell(f"{where}, typing “{text[:20]}” into “{c['name']}”, it shows “{str(got['value'])[:30]}”"
                         + ("" if got["kept"] else f", and the keys went to {got['now']}"))
                await look(f"{where}, with “{text[:20]}” typed into “{c['name']}”")
            if used.out_of_time:
                break
        if used.out_of_time:
            break
        names = [c["name"] for c in buttons(shown)][:PRESSES]
        for n, name in enumerate(names):
            if time.monotonic() > until:
                used.out_of_time = True
                break
            if await opened_by(opener) is None:
                break
            for c in fields(await controls()):
                try:
                    await gateway.fill(page, f'[data-used-at="{c["at"]}"]', TYPED.get(c["type"], TYPED["text"])[-1], source=_SOURCE, timeout=1000)
                except Exception as e:  # noqa: BLE001 - a field that cannot be filled was told of when it was typed into
                    logger.debug("%s: “%s” not filled before a press: %s", where, c["name"], e)
                    continue
            # What is filled in may change what is shown after it (a list it searches), and what is pressed is what is then shown.
            now = await controls()
            same = [c for c in buttons(now) if c["name"] == name]
            # Two buttons that say the same are each pressed: the one shown as that one was.
            c = same[min(names[:n].count(name), len(same) - 1)] if same else None
            if c is None:
                continue
            if not c["reached"]:
                continue  # told of when it was looked at
            if not await press(c, where):
                continue
            used.pressed += 1
            await look(f"{where}, with its fields filled in and “{name}” pressed")
            unreached(f"{where}, after “{name}”", await controls())
    logger.info("used as a person: %s", used.how_much())
    return used


def _same_number(shown: Any, typed: str) -> bool:
    try:
        return shown not in ("", None) and float(shown) == float(typed)
    except ValueError:
        return False


@asynccontextmanager
async def a_webkit(wrap: Callable[[Any], Any] | None = None) -> AsyncIterator[Any]:
    """A WebKit browser, the engine her apps open in, as ``wrap`` gives it (a trial that serves nothing else, where she tries
    unpublished programs); None where WebKit is not here to use, and why is logged."""
    from playwright.async_api import async_playwright

    async with async_playwright() as started:
        try:
            browser = await started.webkit.launch(headless=True)
        except Exception as exc:  # noqa: BLE001 - a host without WebKit tries it in the one browser it has
            logger.info("WebKit is not here to try it in: %s", _first_line(exc))
            yield None
            return
        try:
            yield wrap(browser) if wrap is not None else browser
        finally:
            await browser.close()
