"""Unfinished is measured, not judged: overlaps, cut-off text, contrast, names, and controls that do nothing."""
from __future__ import annotations

from functools import partial

import pytest

from core.rebuilding.how_finished_it_is import what_is_unfinished
from core.rebuilding.the_program_as_built import Part, ProgramAsBuilt

pytestmark = pytest.mark.asyncio

_WORK = Part("work area", 'const p = app.make("div",{class:"page",contenteditable:"true","aria-label":"Document"}); app.work.append(p);')


async def test_a_finished_program_measures_nothing_unfinished(tmp_path):
    program = ProgramAsBuilt("Writer", style=".page{background:#fff;min-height:300px;margin:20px;padding:20px}", parts=[
        _WORK, Part("bold", 'app.command({label:"Bold", icon:"B", group:"Font", run:()=>document.execCommand("bold")});'),
    ])
    assert (await what_is_unfinished(program.write(tmp_path / "p.html"))).count() == 0


async def test_experiment_finishing_measures_the_page_through_its_offline_browser(tmp_path):
    from playwright.async_api import async_playwright

    from core.making.experiment_browser import ExperimentBrowser, open_trial

    path = tmp_path / "experiment.html"
    path.write_text('<!doctype html><button style="width:60px;height:40px"></button>', encoding="utf-8")
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        try:
            experiment = ExperimentBrowser(browser, tmp_path)
            open_document = partial(open_trial, experiment, source="test.experiment_finishing", timeout_ms=5_000)
            seen = await what_is_unfinished(path, browser=experiment, open_document=open_document)
            assert "no name" in seen.said()
            assert browser.contexts == []
        finally:
            await browser.close()


async def test_what_a_person_would_notice_is_measured(tmp_path):
    program = ProgramAsBuilt("Writer", style=".page{background:#fff;color:#ddd;min-height:200px}", parts=[
        Part("work area", 'const p = app.make("div",{class:"page",contenteditable:"true"}); p.textContent="faint words"; app.work.append(p);'),
        Part("ghost", 'document.body.append(app.make("button",{style:"position:fixed;top:44px;left:8px;width:80px;height:30px"}));'),
        Part("sparkle", 'app.command({label:"Sparkle", icon:"*", group:"Font", run:()=>{}});'),
        Part("dark", 'app.command({label:"Dark", icon:"D", group:"View", run:()=>document.body.classList.toggle("dark")});'),
        Part("table", 'app.command({label:"Table", icon:"T", group:"Insert", run:()=>app.ask({title:"Table", fields:[{label:"Rows"}]})});'),
        Part("save", 'app.command({label:"Save", menu:"File", run:()=>app.download("a.txt","x")});'),
    ])
    seen = await what_is_unfinished(program.write(tmp_path / "p.html"))
    said = seen.said()
    assert seen.dead == ["Sparkle"]
    assert "hard to read" in said and "no name" in said and "drawn over each other" in said


async def test_words_on_a_mix_of_two_colours_are_measured_against_the_mix(tmp_path):
    """A mix is computed as color(srgb ...) with channels to 1. LIVE 5 December 2026 a card mixed from two light colours was read as
    black, and the dark words on it as standing out 1.4 to 1."""
    mixed = "background:color-mix(in srgb, #ffffff 92%, #e8eee8);min-height:200px;padding:20px"
    dark = ProgramAsBuilt("Runs", style=f".card{{{mixed}}} .card h1{{color:#252524}}", parts=[
        Part("card", 'const c = app.make("section",{class:"card"}); c.innerHTML = "<h1>This Week</h1>"; app.work.append(c);')])
    assert "hard to read" not in (await what_is_unfinished(dark.write(tmp_path / "dark.html"))).said()
    faint = ProgramAsBuilt("Runs", style=f".card{{{mixed}}} .card h1{{color:#d8d8d8}}", parts=[
        Part("card", 'const c = app.make("section",{class:"card"}); c.innerHTML = "<h1>This Week</h1>"; app.work.append(c);')])
    assert '"This Week" is hard to read' in (await what_is_unfinished(faint.write(tmp_path / "faint.html"))).said()
