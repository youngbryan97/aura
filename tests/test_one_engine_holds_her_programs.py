"""One engine for apps (core/making/pieces/engine.js) holds the programs she was asked for that none of her kits could: a
settings page, a stepped walk through something, a tally between people, a little computer. The fixtures are written by
hand as the engine takes them; nothing learns from them. What reads a request into what the engine takes is not built."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from core.making import pieces

_HER_PROGRAMS = Path(__file__).parent / "fixtures" / "her_programs_on_one_engine.js"


def _in_a_browser(script: str):
    """What ``script`` returns, run in a page of a Chromium of its own."""
    api = pytest.importorskip("playwright.async_api")

    async def run():
        async with api.async_playwright() as started:
            try:
                browser = await started.chromium.launch(headless=True)
            except api.Error as exc:
                pytest.skip(f"no Chromium here: {exc}")
            try:
                page = await browser.new_page()
                return await page.evaluate(script)
            finally:
                await browser.close()

    return asyncio.run(run())


def test_the_programs_no_kit_held_run_on_one_engine():
    script = f"() => {{ const play = () => {{}}; {pieces.bundle(['engine'])}\n{_HER_PROGRAMS.read_text()} }}"
    seen = _in_a_browser(script)
    assert len(seen) == 8
    assert [(name, wrong) for name, wrong in seen if wrong] == []


def test_the_engine_brings_what_it_stands_on():
    assert pieces.with_needs(["engine"])[-1] == "engine"
    assert {"records", "rules", "dates", "clock"} <= set(pieces.with_needs(["engine"]))
