"""What a program keeps when what was made in it is saved, and the file is opened again.

A check that a file was saved looks for the words in it. The words can all be
there while the picture, the indent and the highlight are gone, and a person
finds out when they open the file the next day. LIVE 2026-12-23: a word
processor she had rebuilt held 44 checks of 44 and lost all three.

So each check that held is used a second time. What it does is done, the
program saves every kind of file it knows how to save, and each file is opened
by the same program started afresh, with nothing remembered. Then the check
looks for what it looked for the first time. How to save and how to open are
read from the checks that already did it, so nothing here names a program, a
format or a kind of styling.

Not everything a check sees belongs to the document: a dialog and a count of
words do not. What was made is therefore also carried across exactly as it
stood, with no file in between, and only what that carries is asked of a file.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.rebuilding.checks_a_person_makes import (
    _HELPERS,
    SIDE_BY_SIDE,
    Check,
    Expectation,
    Step,
    _Doing,
)
from core.runtime.errors import record_degradation
from core.runtime.lockdep import checked_semaphore
from core.runtime.page_gateway import get_page_gateway, page_script

logger = logging.getLogger("Rebuilding.Saving")

__all__ = ["Kept", "how_it_saves_and_opens", "what_saving_keeps"]

#: What a check can look for in the work itself, again and again, without doing anything.
_LOOKED_FOR = frozenset({"text", "style", "element", "count"})

#: The longest one check may take to be saved as every kind and opened again, in seconds.
ONE_S = 60.0

_WORK = page_script("() => (document.querySelector('#app-work') || document.body).innerHTML")
_AS_IT_STOOD = page_script("(html) => { (document.querySelector('#app-work') || document.body).innerHTML = html; }")
_CHOICES = page_script("(id) => [...((document.querySelector(`[data-check='${id}']`) || {}).options || [])].map((o) => o.text)")


@dataclass
class Kept:
    """For each kind of file the program saves and can open again: what comes back, and what is lost."""

    comes_back: dict[str, list[str]] = field(default_factory=dict)
    lost: dict[str, list[str]] = field(default_factory=dict)
    #: Kinds it saves and does not open again, so nothing can be said of them from here.
    not_opened: list[str] = field(default_factory=list)
    #: The kind it saves as when nobody picks one.
    its_own: str = ""

    def said(self) -> str:
        """What a file keeps, for the person: the program's own kind with what is lost by name, the others by how much they keep."""
        def of(kind: str) -> int:
            return len(self.comes_back[kind]) + len(self.lost[kind])

        kinds = [kind for kind in self.comes_back if of(kind)]
        if not kinds:
            return ""
        own = self.its_own if self.its_own in kinds else kinds[0]
        line = f"I saved what I made as {own} and opened it again: {len(self.comes_back[own])} of {of(own)} things came back"
        line += f", and these did not: {'; '.join(self.lost[own])}." if self.lost[own] else "."
        others = [f"{kind} {len(self.comes_back[kind])}" for kind in kinds if kind != own]
        return line + (f" Of the same {of(own)}, the other kinds bring back: {', '.join(others)}." if others else "")


def _the_kind(name: str) -> str:
    return Path(name).suffix.lower()


def how_it_saves_and_opens(held: list[Check]) -> tuple[list[list[Step]], list[Step]]:
    """The ways to save, and the way to open, as the checks that held did them, without the words typed to be looked for."""
    saving: list[list[Step]] = []
    opening: list[Step] = []
    for check in held:
        words = [e.target for e in check.expect if e.see == "download" and e.target]
        if any(e.see == "download" for e in check.expect):
            way = [s for s in check.steps if not (s.do == "type" and any(w in s.value for w in words))]
            if way and way not in saving:
                saving.append(way)
        elif not opening and any(s.do == "give_file" for s in check.steps) and any(e.see == "text" for e in check.expect):
            opening = [s for s in check.steps if s.do not in ("give_file", "type")]
    return saving, opening


class _Program:
    """The program at ``url``, started afresh with nothing remembered each time it is opened."""

    def __init__(self, browser: Any, url: str) -> None:
        self.browser, self.url = browser, url
        self._open: list[Any] = []

    async def afresh(self, check: Check) -> _Doing:
        context = await self.browser.new_context(accept_downloads=True, viewport={"width": 1280, "height": 860})
        self._open.append(context)
        page = await context.new_page()
        await get_page_gateway().go_to(page, self.url, source="what_saving_keeps.afresh")
        await get_page_gateway().read(page, _HELPERS)
        return _Doing(page, check)

    async def close(self) -> None:
        for context in self._open:
            await context.close()
        self._open.clear()


async def _do(doing: _Doing, steps: list[Step]) -> str:
    giving = next((s for s in steps if s.do == "give_file"), None)
    if giving is not None:
        doing.to_give = (giving.target or "document.txt", giving.value)
    for step in steps:
        wrong = await doing.step(step)
        if wrong:
            return wrong
    return ""


async def _sees(doing: _Doing, looked_for: list[Expectation], *, within_ms: int = 0) -> bool:
    """Whether all of it is there, looked for again until ``within_ms`` have gone by."""

    async def never() -> None:
        raise RuntimeError("nothing here is reopened by its check")

    waited = 0
    while True:
        if all([(await doing.sees(e, never))[0] for e in looked_for]):
            return True
        if waited >= within_ms:
            return False
        await doing.page.wait_for_timeout(100)
        waited += 100


async def _every_way(program: _Program, ways: list[list[Step]]) -> list[list[Step]]:
    """The ways to save with one more for each other choice in a list one of them chose from: a kind nobody checked is saved too."""
    every = list(ways)
    for way in ways:
        at = next((n for n, s in enumerate(way) if s.do == "choose"), None)
        if at is None:
            continue
        doing = await program.afresh(Check(feature="saving", expect=[Expectation(see="download")]))
        if await _do(doing, way[:at]):
            continue
        box = await get_page_gateway().read(doing.page, page_script("(t) => window.__checks.field(t)"), way[at].target)
        for choice in await get_page_gateway().read(doing.page, _CHOICES, box) or []:
            other = [*way[:at], way[at].model_copy(update={"value": str(choice)}), *way[at + 1:]]
            if other not in every:
                every.append(other)
    return every


async def _saved(doing: _Doing, way: list[Step]) -> tuple[str, bytes] | None:
    """The file that saving this way gives, or None where it gives none."""
    before = len(doing.files)
    if await _do(doing, way):
        return None
    for _ in range(30):
        if len(doing.files) > before:
            return doing.files[-1]
        await doing.page.wait_for_timeout(100)
    return None


async def _one(program: _Program, check: Check, ways: list[list[Step]], opening: list[Step]) -> dict[str, tuple[bool, list[Step]]] | None:
    """For each kind of file, whether what ``check`` made is there when it is opened again, and the way it was saved; None where it made nothing to keep."""
    looked_for = [e for e in check.expect if e.see in _LOOKED_FOR]
    making = await program.afresh(check)
    if await _do(making, check.steps) or not await _sees(making, looked_for):
        return None
    work = await get_page_gateway().read(making.page, _WORK)
    # What holds with nothing made is not something made.
    empty = await program.afresh(check)
    if await _sees(empty, looked_for):
        return None
    await get_page_gateway().read(empty.page, _AS_IT_STOOD, work)
    if not await _sees(empty, looked_for):
        return None
    files: dict[str, tuple[tuple[str, bytes], list[Step]]] = {}
    for way in ways:
        file = await _saved(making, way)
        if file is not None:
            files.setdefault(_the_kind(file[0]), (file, way))

    async def opened(file: tuple[str, bytes]) -> bool:
        again = await program.afresh(check)
        again.to_give = file
        return not await _do(again, opening) and await _sees(again, looked_for, within_ms=1000)

    there = await asyncio.gather(*(opened(file) for file, _way in files.values()))
    return {kind: (back, way) for back, (kind, (_file, way)) in zip(there, files.items(), strict=True)}


async def what_saving_keeps(path: str | Path, held: list[Check], *, browser: Any = None) -> Kept:
    """Save what each check made as every kind of file the program saves, open each again, and say what came back and what was lost."""
    kept = Kept()
    ways, opening = how_it_saves_and_opens(held)
    if not ways or not opening:
        return kept
    url = await asyncio.to_thread(lambda: Path(path).resolve().as_uri())
    # A check that itself saves, opens or closes is about the file and not about something made in the document.
    made = [c for c in held if all(e.see in _LOOKED_FOR for e in c.expect) and opening[0] not in c.steps
            and not any(way[0] in c.steps for way in ways)]
    plain = Check(feature="its words", steps=[Step(do="type", value="Words to find again")],
                  expect=[Expectation(see="text", target="Words to find again")])
    owned = None
    if browser is None:
        from playwright.async_api import async_playwright

        owned = await async_playwright().start()
        browser = await owned.chromium.launch(headless=True)
    try:
        looking = _Program(browser, url)
        try:
            ways = await _every_way(looking, ways)
        finally:
            await looking.close()
        gate = checked_semaphore("what_saving_keeps.side_by_side", SIDE_BY_SIDE,
                                 budget_s=ONE_S * (len(made) // SIDE_BY_SIDE + 2) + 30.0)

        async def bounded(check: Check) -> dict[str, tuple[bool, list[Step]]] | None:
            async with gate:
                program = _Program(browser, url)
                try:
                    return await asyncio.wait_for(_one(program, check, ways, opening), timeout=ONE_S)
                except Exception as why:  # noqa: BLE001 - a page that breaks here says nothing of what a file keeps
                    record_degradation("rebuilding.what_saving_keeps", why, action=f"said nothing of {check.feature!r}")
                    return None
                finally:
                    await program.close()

        # Plain words first. They show which kinds it can open again, and one way to save each is enough for the rest.
        words = await bounded(plain) or {}
        kept.not_opened = sorted(kind for kind, (back, _way) in words.items() if not back)
        kept.its_own = next((kind for kind, (back, way) in words.items() if back and not any(s.do == "choose" for s in way)), "")
        ways = [way for back, way in words.values() if back]
        found = await asyncio.gather(*(bounded(c) for c in made)) if ways else []
    finally:
        if owned is not None:
            await browser.close()
            await owned.stop()
    for kind in (kind for kind, (back, _way) in words.items() if back):
        kept.comes_back[kind], kept.lost[kind] = [], []
        for check, there in zip(made, found, strict=False):
            if there is not None and kind in there:
                (kept.comes_back if there[kind][0] else kept.lost)[kind].append(check.rule or check.feature)
    return kept
