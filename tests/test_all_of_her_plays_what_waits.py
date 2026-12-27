"""A thing that waits for her is played by all of her that can play it, whichever way the request is worded.

LIVE 2026-12-27: told to win a puzzle, only what works a waiting world out played it, and it looked nothing up and remembered
nothing. Told to play the same puzzle, only the rest of her did, and it pressed one shape ten times running.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from core.skills import playing_what_waits as waits
from core.skills import sovereign_browser_drawing as drawing
from core.skills.screen_pursuit_decision_steps import what_she_cannot_foretell
from core.skills.screen_pursuit_on_a_page import LEARNS_BESIDE, OnAPage
from tests.fixtures.worlds_that_wait import WORLDS
from tests.test_she_plays_a_page_that_waits import COLOURS, PAGE, Drawn

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _answers_in_one_picture(monkeypatch):
    monkeypatch.setattr(waits, "AT_REST_S", 0.15)
    monkeypatch.setattr(waits, "LEAST_WAIT_S", 0.12)


async def _with_a_page(world, does):
    """``does`` with a page that shows the world, and where on the page it is drawn."""
    playwright_api = pytest.importorskip("playwright.async_api")
    from core.capabilities.phantom_browser import _chromium_graphics_arguments

    async with playwright_api.async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch(headless=True, args=_chromium_graphics_arguments())
        except playwright_api.Error as why:
            pytest.skip(f"no browser engine: {why}")
        try:
            page = await browser.new_page(viewport={"width": 640, "height": 480})
            drawn = Drawn(world)
            await page.expose_function("acted", drawn.acted)
            await page.set_content(PAGE % COLOURS)
            await page.evaluate("r => show(r)", {"frames": [drawn._picture()], "words": drawn._words()})
            box = await page.locator("canvas").bounding_box()
            return await does(page, (box["x"] / 640, box["y"] / 480, (box["x"] + 384) / 640, (box["y"] + 384) / 480))
        finally:
            await browser.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("asked", ["Play the puzzle on this page and win.", "Play the puzzle on this page for me."])
async def test_both_play_it_however_it_is_asked_for(asked, monkeypatch):
    """The rest of her has the page once the first has got no further, and what it does there is known to both."""
    world = WORLDS["door"]()
    monkeypatch.setattr(drawing, "ROUND_S", 1.5)
    drawing._SHARE_BEGAN.clear()
    turns = []

    async def the_rest_of_her(page, band, goal, url, step, until=None, keep=None):
        play = LEARNS_BESIDE.get()
        assert play is not None and until is not None
        keep.setdefault("turns", []).append(len(play.acts))
        turns.append(keep["turns"])
        assert await OnAPage(page=page, name="her own browser").press("up")
        assert play.acts[-1]["why"] == "another part of me"
        if len(turns) == 3:
            monkeypatch.setattr(drawing, "ROUND_S", 60.0)
        return {"completed": False, "stopped_because": "its turn is up", "requested_attempts": None}

    monkeypatch.setattr(drawing, "_played", the_rest_of_her)
    came = await _with_a_page(world, lambda page, band: drawing._played_by_all_of_her(page, band, asked, "http://a.example/puzzle", {}))
    assert world.won and came["won"], (came, turns)
    assert len(turns) >= 3 and turns[0] is turns[-1]  # what one turn left her, the next has
    assert LEARNS_BESIDE.get() is None


@pytest.mark.asyncio
async def test_a_game_that_goes_on_is_not_taken_for_one_that_hangs(monkeypatch):
    """LIVE 2026-12-27: the executor over her page ends what is silent for ten minutes. She made 182 moves in them, said so to nobody,
    and was cut off at 606 seconds."""
    from core.runtime import action_executor
    from core.skills.sovereign_browser import _saying_it_moves_for

    monkeypatch.setattr(action_executor, "SILENCE_CEILING_S", 3.0)
    world = WORLDS["door"]()

    async def does(page, band):
        async def plays(context):
            _saying_it_moves_for(context)
            began = time.monotonic()
            play = await waits.sits_down_to(page, band, None)
            await play.on(time.monotonic() + 100)
            return {"won": play.ended, "took": time.monotonic() - began}

        return await action_executor._invoke_effect_handler(plays, {}, timeout_s=120.0)

    came = await _with_a_page(world, does)
    assert came["won"] == "won" and came["took"] > 3.0, came


@pytest.mark.asyncio
async def test_what_another_part_of_her_does_is_learned_from_and_not_done_again():
    world = WORLDS["door"]()

    async def does(page, band):
        play = await waits.sits_down_to(page, band, None)
        held = LEARNS_BESIDE.set(play)
        try:
            hand = OnAPage(page=page, name="her own browser")
            offered = [SimpleNamespace(name=name) for name in ("up", "down", "tab", 'click "the shape"')]
            # The page is worked with four keys. What it is not worked with is not offered.
            assert [one.name for one in what_she_cannot_foretell(offered, {"layout": []})] == ["up", "down"]
            for _step in range(12):
                was = play.world.picture.copy()
                assert await hand.press("up")
                if (play.world.picture == was).all():
                    # A wall in her way: the picture is the same, and what comes of the key on it is known.
                    assert play.knows_what_comes_of("up")
                    assert [one.name for one in what_she_cannot_foretell(offered, {"layout": []})] == ["down"]
                    assert what_she_cannot_foretell(offered[:1], {"layout": []}) == []
                    return len(play.acts)
            raise AssertionError("no wall was come to")
        finally:
            LEARNS_BESIDE.reset(held)
            await play.seat.leave()

    assert await _with_a_page(world, does) == world.acts


@pytest.mark.asyncio
async def test_she_makes_room_where_she_gets_no_further(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(waits, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(waits, "monotonic_time", lambda: clock[0])

    async def nothing(*_what):
        return True

    play = waits._Play(SimpleNamespace(does=nothing, at_rest=nothing), None, world=SimpleNamespace(next=lambda: waits.Act("up"), why="", picture=None))
    play.world.picture = SimpleNamespace(shape=(2, 2))

    async def came_of(_act, _drawn):
        clock[0] += 10.0
        if len(play.acts) == 2:
            play.stages.append(2)
        return True

    play._still_as_read = play._keep = nothing
    play._came_of = came_of
    await play.on(1000.0, turn=30.0)
    assert (len(play.acts), play.stopped) == (5, waits.NO_FURTHER)
    await play.on(1000.0, turn=30.0)
    assert len(play.acts) == 8  # come back to, she goes on from where she was
