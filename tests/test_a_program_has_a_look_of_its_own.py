"""A program she makes has a look of its own: its ground, what stands on it, its type, corners and spacing, chosen for what it
is, with every colour worked out from them standing out as far as the standard asks.

Bryan, 28 November 2026: "polish, look, detail do matter with these apps. they dont all have to be generic ai looking builds.
we can add some genunine quality to them". Every program was set on the same grey and white, in the same type, with only
its accent its own.
"""
from __future__ import annotations

import pytest

from core.making.design import (
    A_CONTROL_STANDS_OUT,
    QUIET_STANDS_OUT,
    STANDS_OUT,
    TYPE,
    Design,
    Look,
    _contrast,
    tokens_of,
)
from core.making.trying import page_of

GROUNDS = ["#0b1d2e", "#f4ecd8", "#1a1a1a", "#ffffff", "#2b1a3d", "#e8f4ea", "#7a7a7a", "#004d40"]
ACCENTS = ["#ffd166", "#4c6ef5", "#e63946", "#2a9d8f", "#f4a261", "#111111", "#fefefe"]


@pytest.mark.parametrize("ground", GROUNDS)
@pytest.mark.parametrize("accent", ACCENTS)
def test_every_colour_worked_out_stands_out_as_far_as_the_standard_asks(ground, accent):
    t = tokens_of(Look(accent=accent, ground=ground))
    assert _contrast(t["--ink"], t["--surface"]) >= STANDS_OUT and _contrast(t["--ink"], t["--ground"]) >= QUIET_STANDS_OUT
    assert _contrast(t["--quiet"], t["--surface"]) >= QUIET_STANDS_OUT and _contrast(t["--quiet"], t["--ground"]) >= QUIET_STANDS_OUT
    # What is good, bad or to be watched, which the window's own Start over is said in: LIVE 5 December 2026 at 2.4 to 1 on a dark look.
    for signal in ("--good", "--bad", "--warm"):
        assert min(_contrast(t[signal], t["--surface"]), _contrast(t[signal], t["--ground"])) >= STANDS_OUT, (signal, t[signal])
        assert _contrast(t[signal], t["--on-accent"]) >= QUIET_STANDS_OUT, (signal, t[signal])
    assert _contrast(t["--accent"], t["--ground"]) >= A_CONTROL_STANDS_OUT
    assert _contrast(t["--on-accent"], t["--accent"]) >= QUIET_STANDS_OUT
    assert t["color-scheme"] == ("dark" if ground in ("#0b1d2e", "#1a1a1a", "#2b1a3d", "#004d40") else "light") or ground == "#7a7a7a"


def test_a_look_that_chooses_nothing_leaves_the_page_as_it_was():
    assert tokens_of(Look()) == {}
    assert tokens_of(Look(type="serif", corners="sharp", density="airy")) == {"--font": TYPE["serif"], "--round": "3px", "--space": "11px"}


def _night_sea() -> Design:
    return Design(name="Lighthouse Keeper", kind="app", about="Keep the light.", rules=[], state={},
                  look=Look(accent="#ffd166", ground="#0b1d2e", type="serif", corners="round", density="airy"))


def test_the_page_carries_its_look_over_the_frames_and_the_systems():
    page = page_of(_night_sea(), "({ initial() { return {}; }, view(s, ui) { return ui.col(ui.text('hi')); } })")
    assert ":root:root { --ground: #0b1d2e;" in page and f"--font: {TYPE['serif']};" in page and "color-scheme: dark;" in page
    assert '"own": true' in page


def test_in_a_browser_the_look_is_what_is_seen(tmp_path):
    api = pytest.importorskip("playwright.async_api")
    import asyncio

    path = tmp_path / "p.html"
    path.write_text(page_of(_night_sea(), "({ initial() { return {}; }, update(s, e) { return s; }, view(s, ui) { "
                                          "return ui.col(ui.text('hi'), ui.button('Go', 'go', {primary: true})); } })"), encoding="utf-8")

    async def go():
        async with api.async_playwright() as started:
            try:
                browser = await started.chromium.launch(headless=True)
            except api.Error as exc:
                pytest.skip(f"no browser: {exc}")
            page = await browser.new_page(color_scheme="light")
            await page.goto(path.as_uri())
            seen = await page.evaluate("""() => { const b = getComputedStyle(document.body);
                return {ground: b.backgroundColor, font: b.fontFamily, accent: getComputedStyle(document.documentElement).getPropertyValue('--accent').trim()}; }""")
            await browser.close()
            return seen

    seen = asyncio.run(go())
    assert seen["ground"] == "rgb(11, 29, 46)", "its ground, though the system is light"
    assert "Iowan Old Style" in seen["font"]
    assert _contrast(seen["accent"], "#0b1d2e") >= A_CONTROL_STANDS_OUT, "the frame does not darken its accent again"


def _checked_in_a_browser(view: str, tmp_path) -> dict:
    api = pytest.importorskip("playwright.async_api")
    import asyncio

    design = Design(name="Tally", kind="app", about="Count things.", rules=[], state={})
    path = tmp_path / "c.html"
    program = "({ initial() { return { n: 0, on: false }; }, update(s, e) { if (e.name === 'add') s.n++; if (e.name === 'pick') s.on = !s.on; return s; }, view(s, ui) { return " + view + "; } })"
    path.write_text(page_of(design, program, tests=""), encoding="utf-8")

    async def go():
        async with api.async_playwright() as started:
            try:
                browser = await started.chromium.launch(headless=True)
            except api.Error as exc:
                pytest.skip(f"no browser: {exc}")
            page = await browser.new_page()
            await page.goto(path.as_uri())
            got = await page.evaluate("() => Object.fromEntries(Frame.tried(PROGRAM, null, false).generic.map((r) => [r.name, r.ok]))")
            await browser.close()
            return got

    return asyncio.run(go())


def test_an_icon_alone_and_the_windows_own_controls_drawn_again_are_each_a_check_of_any_program(tmp_path):
    """LIVE 28 November 2026: a run tracker set three arrows between two weeks beside no figure, and a dinner planner drew its own
    Undo, Start over and Help beneath the window's."""
    good = _checked_in_a_browser("ui.card(ui.title('Tally'), ui.stat('Counted', s.n, {sub: '+1 today', trend: 'up'}), "
                                 "ui.chip('Picked', 'pick', null, s.on), ui.row(ui.icon('star'), ui.text('A favourite')), ui.button('Add', 'add', null, {icon: 'plus'}))", tmp_path)
    assert good["an icon stands beside words or on something used"] and good["what the window does is not drawn again in it"]
    bad = _checked_in_a_browser("ui.card(ui.column(ui.icon('arrow-right'), ui.icon('arrow-right')), ui.button('Undo', 'add', null), "
                                "ui.button('Add', 'add', null))", tmp_path)
    assert bad["an icon stands beside words or on something used"] is False
    assert bad["what the window does is not drawn again in it"] is False


def test_a_helper_reached_from_view_is_used_and_one_reached_by_nothing_is_not(tmp_path):
    """LIVE 29 November 2026: a plant tracker's add_plant, water_plant and four more were written and nothing reached them; the
    frame's own rnd, pick and play beside every program are not the program's."""
    api = pytest.importorskip("playwright.async_api")
    import asyncio

    design = Design(name="Tally", kind="app", about="Count things.", rules=[], state={})

    def checked(program: str) -> bool:
        path = tmp_path / "u.html"
        path.write_text(page_of(design, program, tests=""), encoding="utf-8")

        async def go():
            async with api.async_playwright() as started:
                try:
                    browser = await started.chromium.launch(headless=True)
                except api.Error as exc:
                    pytest.skip(f"no browser: {exc}")
                page = await browser.new_page()
                await page.goto(path.as_uri())
                got = await page.evaluate("() => Object.fromEntries(Frame.tried(PROGRAM, null, false).generic.map((r) => [r.name, [r.ok, r.why]]))")
                await browser.close()
                return got["what is written in it is used"]

        return asyncio.run(go())

    base = "initial() { return { n: 0 }; }, update(s, e) { if (e.name === 'add') s.n++; return s; }, "
    ok, _why = checked("({ " + base + "label(s) { return 'Counted ' + s.n; }, view(s, ui) { return ui.card(ui.text(this.label(s)), ui.button('Add', 'add', null)); } })")
    assert ok
    ok, why = checked("({ " + base + "label(s) { return 'Counted ' + s.n; }, view(s, ui) { return ui.card(ui.text('Counted ' + pick([s.n])), ui.button('Add', 'add', null)); } })")
    assert not ok and why.startswith("label: written in it, and nothing it does reaches it") and "pick" not in why
