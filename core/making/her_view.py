"""Her own view of what she made, as somebody using it would see it.

Bryan, 27 November 2026: "aura should be able to actually reason about taste". What she made is opened as it is: as it
opens, where each of its tests leaves it, and at a phone's width. Her eyes say what is on each screen
(core/perception/her_eyes.py), and her own model reads that, what was asked and what it is for, and says what she thinks of
it, what works in it, and what she would change. What she would change is built in as rules of it, tested like any other,
and then she looks again: what she does not think better made is taken back. Nothing here says what good is; she does.
"""
from __future__ import annotations

import base64
import json
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

from core.making.design import Design, Look
from core.runtime.page_gateway import get_page_gateway, page_script

logger = logging.getLogger("Aura.Making.HerView")

__all__ = ["AChange", "Compared", "Eyes", "HerView", "Shot", "as_she_saw_it", "compared", "her_eyes", "her_view_of", "looked_at", "most_unlike"]

#: Her eyes: what they see in a picture, asked a question of it. The picture is a PNG, base64.
Eyes = Callable[[str, str], Awaitable[str]]
#: The windows it is looked at in: those it is measured in (core/rebuilding/how_finished_it_is.py), so that what her eyes say of
#: each can be weighed against what was measured there. A phone's width, which nothing measured, had her eyes find a button
#: cut off that was not (LIVE 28 November 2026).
WIDE, NARROW = (1280, 860), (820, 860)
#: How many of the states its tests leave it in she looks at: those least like each other and like how it opens.
STATES = 3
#: How many changes she makes of one look.
CHANGES = 4
#: How long what she writes of it as she thinks may run, and that written in its shape, in tokens: a page of prose, as her
#: objectives are thought out (core/agency/her_objectives.py).
WRITES, SHAPES = 700, 900
#: Where each of its tests leaves it, read in the page that tries it.
_ENDS = page_script("() => Frame.ends(PROGRAM, window.TESTS || [])")
#: Where a game is as it is played as well as it can be, at the moments it is looked at (frame.js, moments).
_MOMENTS = page_script("() => Frame.moments(PROGRAM)")
#: What a screen holds, read from the page and not from a picture of it: its headings, its buttons and whether each can be used
#: and is in the window, its fields, how much each list holds, and the words it shows. LIVE 28 November 2026 her eyes saw a
#: button cut off and three buttons drawn twice that were not; what the page holds stands beside what they say.
_HOLDS = page_script("""() => {
  const shown = (el) => { const r = el.getBoundingClientRect(), s = getComputedStyle(el); return r.width > 1 && r.height > 1 && s.visibility !== "hidden" && s.display !== "none" && Number(s.opacity) > 0.05; };
  const text = (el) => (el.innerText || el.getAttribute("aria-label") || el.getAttribute("placeholder") || "").replace(/\\s+/g, " ").trim();
  const all = (q) => [...document.querySelectorAll(q)].filter(shown);
  const out = (el) => { const r = el.getBoundingClientRect(); return r.right > innerWidth + 1 || r.left < -1; };
  return {
    headings: all("h1, h2, h3, header strong").map(text).filter(Boolean).slice(0, 12),
    buttons: all("button").map((b) => text(b) + (b.disabled ? " (cannot be used now)" : "") + (out(b) ? " (past the edge of the window)" : "")).filter(Boolean).slice(0, 30),
    fields: all("input, select, textarea").map((f) => { const l = f.closest("label"); return (l && text(l)) || f.getAttribute("aria-label") || f.placeholder || f.type; }).slice(0, 20),
    lists: all("ul.list, tbody").map((u) => u.children.length),
    words: all("p, .note, .empty strong, .badge, .big").map(text).filter(Boolean).slice(0, 20),
  };
}""")


def _as_held(held: Any) -> str:
    """What a screen holds, said plainly."""
    if not isinstance(held, dict):
        return ""
    parts = [f"{name}: " + "; ".join(f"“{x}”" for x in held.get(name) or []) for name in ("headings", "buttons", "fields") if held.get(name)]
    parts += [f"lists holding {', '.join(str(n) for n in held['lists'])} items"] if held.get("lists") else []
    parts += ["words shown: " + "; ".join(f"“{x}”" for x in held["words"])] if held.get("words") else []
    return ". ".join(parts)
#: What her eyes are asked of each screen.
LOOK = ("Say what is on this screen and how it is drawn: what is where, the colours, the type, the spacing, the buttons and "
        "what they say, and anything that looks unfinished, crowded, cut off, out of line or hard to read.")


class AChange(BaseModel):
    # What is wrong now and what will be so are said apart: said as one, what was wrong was built in as a rule. LIVE 29 November 2026
    # "The start panel text is broken. The description sentence has repeated words" was a rule of Fence Dash, and was written to.
    now: str = Field(default="", description="What is wrong with it now, as you see it.")
    change: str = Field(description="What will be so once it is changed: something it does, or a way it looks, that can be seen to be so.")
    why: str = Field(default="", description="Why it would be better made so.")


class HerView(BaseModel):
    thinks: str = Field(description="What you think of it, in your own words.")
    works: list[str] = Field(default_factory=list, max_length=4, description="What works in it.")
    would_change: list[AChange] = Field(default_factory=list, max_length=CHANGES,
                                        description="What you would change to make it better made; nothing where you would leave it as it is.")
    about: str = Field("", max_length=300, description="The words it opens with, under its name, where you would say them otherwise; "
                                                       "nothing where they are right as they are.")
    look: Look | None = Field(None, description="The look you would give it, where you would give it another than it has, for what it is "
                                                "and who it is for: its ground, what stands on it, its accent, type, corners and density. "
                                                "Nothing where its look is right as it is.")


class Compared(BaseModel):
    better: bool = Field(description="Whether it is better made now than it was before the change.")
    thinks: str = Field(default="", description="What you think of the change, in your own words.")


@dataclass
class Shot:
    """One screen of it: what it shows, the picture, and what her eyes saw in it."""

    caption: str
    png: str
    seen: str = ""
    #: What the page held there, read from the page itself.
    holds: str = ""


async def her_eyes(prompt: str, png: str) -> str:
    """What her own eyes see in a screen, said plainly."""
    from core.perception.her_eyes import look_with_her_eyes, plainly

    return plainly(await look_with_her_eyes(prompt, png, max_tokens=500, timeout_s=120.0))


def _words(state: Any) -> set[str]:
    return set(re.findall(r"\w+", json.dumps(state, ensure_ascii=False, sort_keys=True).lower()))


def _unlike(a: set[str], b: set[str]) -> float:
    return 1.0 - len(a & b) / max(1, len(a | b))


def most_unlike(first: Any, ends: list[tuple[str, Any]], most: int = STATES) -> list[tuple[str, Any]]:
    """Of the states its tests leave it in, those least like how it opens and like each other, one at a time."""
    had, out = [_words(first)], []
    left = [(name, state, _words(state)) for name, state in ends if isinstance(state, dict)]
    while left and len(out) < most:
        name, state, words = max(left, key=lambda one: min(_unlike(one[2], seen) for seen in had))
        if min(_unlike(words, seen) for seen in had) <= 0.0:
            break
        out.append((name, state))
        had.append(words)
        left = [one for one in left if one[0] != name]
    return out


async def _ends(design: Design, code: str, tests: str, browser: Any) -> list[tuple[str, Any]]:
    """Where each of its tests leaves it."""
    from core.making.trying import page_of

    page = await get_page_gateway().new_page(browser, source="making.her_view")
    try:
        await page.set_content(page_of(design, code, tests=tests), wait_until="load")
        got = await get_page_gateway().read(page, _ENDS, source="making.her_view")
        return [(str(name), state) for name, state in got or []]
    finally:
        await page.close()


async def _moments(design: Design, code: str, browser: Any) -> list[tuple[str, Any]]:
    """Where a game is as it is played as well as it can be: a few seconds in, just after it scored most at once, halfway, and
    the moment before it ended."""
    from core.making.trying import page_of

    page = await get_page_gateway().new_page(browser, source="making.her_view")
    try:
        await page.set_content(page_of(design, code, tests=""), wait_until="load")
        got = await get_page_gateway().read(page, _MOMENTS, source="making.her_view")
        return [(str(caption), state) for caption, state in got or [] if isinstance(state, dict)]
    finally:
        await page.close()


async def _shot(caption: str, html: str, browser: Any, size: tuple[int, int]) -> Shot:
    page = await get_page_gateway().new_page(browser, source="making.her_view", viewport={"width": size[0], "height": size[1]})
    try:
        await page.set_content(html, wait_until="load")
        await page.wait_for_timeout(450)  # what comes in has come in
        png = base64.b64encode(await page.screenshot(type="png")).decode("ascii")
        try:
            holds = _as_held(await get_page_gateway().read(page, _HOLDS, source="making.her_view"))
        except Exception as why:  # noqa: BLE001 - a screen whose page cannot be read is looked at with her eyes alone
            logger.info("What %s holds was not read: %s", caption, why)
            holds = ""
        return Shot(caption, png, holds=holds)
    finally:
        await page.close()


async def looked_at(design: Design, code: str, tests: str, browser: Any, *, pictures: dict[str, str] | None = None,
                    ends: list[tuple[str, Any]] | None = None) -> list[Shot]:
    """It as it opens, at a phone's width, and where the tests that leave it least like that leave it."""
    from core.making.trying import page_of

    shots = [await _shot("as it opens", page_of(design, code, pictures=pictures), browser, WIDE)]
    # A game is seen as it is played, and not only as it opens under its start panel. LIVE 29 November 2026 her eyes saw her
    # games only as they open, and what she would change of them was the window's own menu, for twenty minutes of fifty.
    if design.kind == "game":
        try:
            moments = await _moments(design, code, browser)
        except Exception as why:  # noqa: BLE001 - a game that cannot be played to be looked at is looked at as it opens
            logger.info("%s was not played to be looked at: %s", design.name, why)
            moments = []
        for caption, state in moments:
            at = f"window.__playFrom = {json.dumps(state, ensure_ascii=False)}; window.__still = true;"
            shots.append(await _shot(f"as it is played, {caption}", page_of(design, code, pictures=pictures, before=at), browser, WIDE))
    if design.kind in {"app", "site"}:
        shots.append(await _shot("in a narrow window, as it opens", page_of(design, code, pictures=pictures), browser, NARROW))
    if design.kind == "app" and tests.strip():
        try:
            states = ends if ends is not None else await _ends(design, code, tests, browser)
        except Exception as why:  # noqa: BLE001 - what its tests leave it in is more to look at, and it is looked at without it
            logger.info("Where its tests leave %s was not read: %s", design.name, why)
            states = []
        for name, state in most_unlike(design.state, states):
            opened_in = f"window.__openIn = {json.dumps(state, ensure_ascii=False)};"
            shots.append(await _shot(f"where the test “{name}” leaves it", page_of(design, code, pictures=pictures, before=opened_in), browser, WIDE))
    return shots


async def as_she_saw_it(shots: list[Shot], eyes: Eyes) -> list[Shot]:
    """Each screen with what her eyes saw on it; a screen they could not see is left out."""
    out = []
    for shot in shots:
        try:
            seen = " ".join(str(await eyes(LOOK, shot.png)).split())
        except (RuntimeError, TimeoutError, OSError, ValueError) as why:
            logger.info("Her eyes did not see %s: %s", shot.caption, why)
            continue
        if seen:
            out.append(Shot(shot.caption, shot.png, seen, shot.holds))
    return out


def _read(shots: list[Shot]) -> str:
    return "\n\n".join(f"{shot.caption.capitalize()}: {shot.seen}" + (f"\nWhat the page holds there, read from it: {shot.holds}" if shot.holds else "")
                       for shot in shots)


async def _thought_out(question: str, given: str, shape: type[BaseModel], *, ask: Callable[..., Awaitable[Any]],
                       write: Callable[..., Awaitable[str]], how: dict[str, Any]) -> Any:
    """Her model asked ``question``: what she writes as she thinks it, then that written in ``shape``. Held to a shape from
    the start her model writes the shape and skips the thinking (interface/routes/her_own_time.py, _thinks)."""
    words = await write(question, WRITES, given=given, **how)
    if not str(words or "").strip():
        return None
    return await ask(f"What you wrote of it:\n\n{words}\n\nWrite that in this shape.", shape, SHAPES, given=given)


async def her_view_of(shots: list[Shot], *, asked: str, design: Design, ask: Callable[..., Awaitable[Any]], write: Callable[..., Awaitable[str]],
                      how: dict[str, Any] | None = None, before: dict[str, Any] | None = None, measured: str = "") -> HerView | None:
    """What she thinks of it as she sees it; None where her model gave nothing that could be read. ``how`` is how her model is
    to be given room to think; ``before`` is what she thought when she last looked, and what came of it; ``measured`` is what
    was measured of it in its page, which her eyes may not have seen as it is."""
    # What was asked and what it is for, as whoever uses it knows them; its rules are its tests', and are left to them.
    window = ("\n\nThe window it runs in has Undo, Start over and Help of its own, in the bar above it: they are the window's, not the program's."
              if design.kind == "app" else
              "\n\nThe window it runs in has its start, pause and end panels, and the bar above the picture with what it counts and Pause: "
              "they are the window's, the same for every game, not the program's. The start panel shows its name and the words it opens "
              f"with, which are its own: “{design.about}”."
              if design.kind == "game" else "")
    given = (f"Somebody asked for this:\n{asked}\n\nYou made it: {design.name}. {design.about}{window}\n\n"
             f"This is how it looks, as your eyes saw it:\n\n{_read(shots)}"
             + (f"\n\nMeasured in its page, in a wide and a narrow window: {measured}" if measured else "")
             + (f"\n\nWhen you last looked at it you thought: {before['thinks']}\nWhat you would have changed then: "
                + "; ".join(before.get("would_change") or ["nothing"]) + (f"\nWhat came of it: {before['came']}" if before.get("came") else "")
                if before and before.get("thinks") else ""))
    view = await _thought_out("What do you think of it, as somebody who would use it? What works in it, and what would you change to "
                              "make it better made: more finished, clearer, better to use?", given, HerView, ask=ask, write=write, how=how or {})
    return view if isinstance(view, HerView) and view.thinks.strip() else None


async def compared(before: list[Shot], after: list[Shot], view: HerView, *, ask: Callable[..., Awaitable[Any]], write: Callable[..., Awaitable[str]],
                   how: dict[str, Any] | None = None) -> Compared | None:
    """Whether she thinks it better made after her changes than before them; None where her model gave nothing to read."""
    changes = "\n".join(f"- {c.change}" for c in view.would_change)
    given = f"You changed something you made:\n{changes}\n\nBefore, as your eyes saw it:\n\n{_read(before)}\n\nNow:\n\n{_read(after)}"
    got = await _thought_out("Is it better made now?", given, Compared, ask=ask, write=write, how=how or {})
    return got if isinstance(got, Compared) else None
