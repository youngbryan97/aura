"""What stands still on a page until she acts is played there with her own eyes, keys and pointer.

LIVE 2026-12-24: on the page of one such game she stopped after ninety acts and said it no longer waited for her. One answer had
come late, three times the longest answer was how long she gave the next, and a picture that did nothing then looked like one
that never comes to rest. On two more she stopped at the first answer that was drawn step by step over some seconds.
"""
from __future__ import annotations

import time

import numpy as np
import pytest

from core.skills import playing_what_waits as waits
from tests.fixtures.still_more_worlds_that_wait import STILL_MORE
from tests.fixtures.worlds_that_wait import WORLDS

pytestmark = pytest.mark.unit

COLOURS = ["#000000", "#1e93ff", "#f93c31", "#4fcc30", "#ffdc00", "#999999", "#e53aa3", "#ff851b", "#87d8f1", "#921231",
           "#555555", "#ffffff", "#aa7711", "#113355", "#22bb99", "#7744cc"]
PAGE = """<canvas id="c" width="384" height="384" tabindex="0"></canvas><div id="t"></div><script>
const c = document.getElementById("c"), x = c.getContext("2d"), COLOURS = %s;
const NAMES = {ArrowUp: "up", ArrowDown: "down", ArrowLeft: "left", ArrowRight: "right", " ": "space", r: "restart"};
let busy = Promise.resolve(), wide = 1;
async function show(r) {
  for (const f of r.frames) {
    wide = Math.floor(384 / Math.max(f.length, f[0].length)); x.fillStyle = "#000000"; x.fillRect(0, 0, 384, 384);
    f.forEach((row, i) => row.forEach((v, j) => { x.fillStyle = COLOURS[v]; x.fillRect(j * wide, i * wide, wide, wide); }));
    if (r.frames.length > 1) await new Promise(d => setTimeout(d, 60));
  }
  document.getElementById("t").textContent = r.words;
}
const act = (key, down, across) => { busy = busy.then(() => window.acted(key, down, across)).then(show); };
addEventListener("keydown", e => { if (NAMES[e.key] && !e.repeat) act(NAMES[e.key], null, null); });
c.addEventListener("mousedown", e => { const b = c.getBoundingClientRect(); act("press", Math.floor((e.clientY - b.top) / wide), Math.floor((e.clientX - b.left) / wide)); });
</script>"""


class Drawn:
    """One of the small worlds as a page shows it, in a frame that every stage of it fits, and what each act led to."""

    def __init__(self, world, slow_at: int = 0) -> None:
        self.world, self.slow_at = world, slow_at
        self.wide = 64

    def _picture(self) -> list[list[int]]:
        if not self.world.won:
            self.last = self.world.draw()
        framed = np.zeros((self.wide, self.wide), int)
        framed[:self.last.shape[0], :self.last.shape[1]] = self.last
        return framed.tolist()

    def _words(self) -> str:
        keys = ", ".join([*self.world.keys, *(["click"] if self.world.presses else [])])
        many = len(self.world.maps)
        return f"Level {min(self.world.stage + 1, many)} of {many}. Controls: {keys}. Press R to restart the level." + (" You win." if self.world.won else " Game over." if self.world.over else "")

    async def acted(self, key, down, across):
        was = self._picture()
        self.world.act(key, None if down is None else (down, across))
        now = self._picture()
        steps = [was, now] * 40 if self.world.acts == self.slow_at else []
        return {"frames": [*steps, now], "words": self._words()}


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "slow_at"), [("door", 0), ("knobs", 0), ("harm", 9)])
async def test_it_is_played_to_its_end(name, slow_at, monkeypatch):
    # These pages answer in one picture, so there is no pause among several to wait out.
    monkeypatch.setattr(waits, "AT_REST_S", 0.15)
    monkeypatch.setattr(waits, "LEAST_WAIT_S", 0.12)
    playwright_api = pytest.importorskip("playwright.async_api")
    from core.capabilities.phantom_browser import _chromium_graphics_arguments

    world = {**WORLDS, **STILL_MORE}[name]()
    drawn = Drawn(world, slow_at)
    async with playwright_api.async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch(headless=True, args=_chromium_graphics_arguments())
        except playwright_api.Error as why:
            pytest.skip(f"no browser engine: {why}")
        try:
            page = await browser.new_page(viewport={"width": 640, "height": 480})
            await page.expose_function("acted", drawn.acted)
            await page.set_content(PAGE % COLOURS)
            await page.evaluate("r => show(r)", {"frames": [drawn._picture()], "words": drawn._words()})
            box = await page.locator("canvas").bounding_box()
            band = box["x"] / 640, box["y"] / 480, (box["x"] + 384) / 640, (box["y"] + 384) / 480
            played = await waits.played_as_it_waits(page, band, "Play this game and win.", time.monotonic() + 100, None)
        finally:
            await browser.close()
    assert played is not None and played["won"], played
    assert played["stages_ended_at"][-1] == world.acts


def _seat(monkeypatch, changes_at):
    """A seat before a picture that changes at those times after an act, on a clock that runs as she looks."""
    clock = [100.0]
    monkeypatch.setattr(waits, "monotonic_time", lambda: clock[0])

    async def passes(seconds):
        clock[0] += seconds

    monkeypatch.setattr(waits.asyncio, "sleep", passes)
    seat = waits.HerSeat(None, (0.0, 0.0, 1.0, 1.0))

    async def looks():
        return np.full((2, 2, 3), sum(clock[0] >= 100.0 + at for at in changes_at))

    seat.looks = looks
    return seat, clock


@pytest.mark.parametrize(("words", "keys", "pointer"), [
    ("Level 1 of 8. Controls: space, click, Z takes the last move back. Press R to restart the level.", ("space",), True),
    ("Keys: left / right. Press R to restart the level.", ("left", "right"), False),
    ("Controls: click. Press R to restart the level.", (), True),
])
def test_a_headed_list_names_what_it_is_worked_with(words, keys, pointer):
    assert waits._controls(words) == (keys, pointer)


def test_a_picture_with_nothing_small_left_in_it_is_read_on_the_same_squares():
    seat = waits.HerSeat(None, (0.0, 0.0, 1.0, 1.0))
    pixels = np.zeros((64, 64, 3), np.uint8)
    pixels[:32] = 90
    small = pixels.copy()
    small[4:8, 4:8] = 200
    assert seat.squares(small).shape == seat.squares(pixels).shape == (16, 16)


@pytest.mark.asyncio
async def test_one_late_answer_does_not_make_a_still_picture_one_that_goes_on(monkeypatch):
    seat, clock = _seat(monkeypatch, [])
    seat.answers = [0.1] * 20 + [2.9]
    assert await seat.at_rest(await seat.looks(), 100.0) is not None
    assert clock[0] - 100.0 <= waits.MOST_WAIT_S + 0.1


@pytest.mark.asyncio
async def test_an_answer_drawn_step_by_step_is_watched_to_its_end(monkeypatch):
    seat, _clock = _seat(monkeypatch, [0.1 * step for step in range(1, 120)])
    assert (await seat.at_rest(np.zeros((2, 2, 3)), 100.0)).max() == 119


@pytest.mark.asyncio
async def test_a_browser_that_gave_no_picture_for_half_a_minute_is_not_a_game_that_stood_still(monkeypatch):
    seat, clock = _seat(monkeypatch, [30.4])
    drawn = seat.looks

    async def looks():
        return None if 100.05 < clock[0] < 130.0 else await drawn()

    seat.looks = looks
    assert (await seat.at_rest(np.zeros((2, 2, 3)), 100.0)).max() == 1


@pytest.mark.asyncio
async def test_a_browser_that_gives_no_picture_at_all_is_not_waited_for_without_end(monkeypatch):
    seat, clock = _seat(monkeypatch, [])

    async def looks():
        return None

    seat.looks = looks
    assert await seat.at_rest(np.zeros((2, 2, 3)), 100.0) is None and clock[0] < 100.0 + waits.COMES_TO_REST_S + 1


@pytest.mark.asyncio
async def test_a_look_that_comes_to_nothing_is_taken_again(monkeypatch):
    seat, _clock = _seat(monkeypatch, [0.2])
    looks, missed = seat.looks, iter([True, True, False, True])

    async def now_and_then():
        return None if next(missed, False) else await looks()

    seat.looks = now_and_then
    assert (await seat.at_rest(np.zeros((2, 2, 3)), 100.0)).max() == 1


@pytest.mark.asyncio
async def test_what_goes_by_itself_is_not_taken_for_one_that_waits(monkeypatch):
    seat, _clock = _seat(monkeypatch, [0.1 * step for step in range(1, 1400)])
    assert await seat.at_rest(np.zeros((2, 2, 3)), 100.0) is None


@pytest.mark.asyncio
async def test_a_pause_among_the_pictures_of_one_act_is_not_its_end(monkeypatch):
    seat, _clock = _seat(monkeypatch, [0.06, 0.12, 0.84])
    assert (await seat.at_rest(np.zeros((2, 2, 3)), 100.0)).max() == 3


@pytest.mark.asyncio
async def test_on_a_slow_computer_the_pause_is_as_much_longer(monkeypatch):
    seat, _clock = _seat(monkeypatch, [0.2, 0.4, 0.6, 2.6])
    assert (await seat.at_rest(np.zeros((2, 2, 3)), 100.0)).max() == 4


@pytest.mark.asyncio
async def test_what_changed_after_she_read_it_is_read_again_before_she_acts(monkeypatch):
    seat, clock = _seat(monkeypatch, [0.1, 5.0])

    async def words():
        return "Level 1 of 3."

    seat.words, seat.squares, seen = words, lambda drawn: drawn[..., 0], []
    play = waits._Play(seat, None)
    play.world = type("World", (), {"picture": np.zeros((2, 2)), "see": lambda _self, picture, stage: seen.append((int(picture.max()), stage))})()
    play.drawn = await seat.at_rest(np.zeros((2, 2, 3)), 100.0)
    assert await play._still_as_read()
    clock[0] = 106.0
    assert not await play._still_as_read()
    assert seen == [(2, 1)]
    assert await play._still_as_read()


async def _answered(seat, clock, *at):
    """One act more, answered at those times after it, and how long she watched."""
    began = clock[0]
    before = np.zeros((2, 2, 3))

    async def looks():
        return np.full((2, 2, 3), sum(clock[0] >= began + one for one in at))

    seat.looks = looks
    came = await seat.at_rest(before, began)
    return int(came.max()), clock[0] - began


@pytest.mark.asyncio
async def test_a_page_that_answers_in_one_picture_is_not_watched_a_second_each_time(monkeypatch):
    seat, clock = _seat(monkeypatch, [])
    took = [(await _answered(seat, clock, 0.1))[1] for _act in range(waits.WATCHED + 1)]
    assert min(took[:-1]) >= waits.AT_REST_S and took[-1] <= 0.1 + 2 * waits.A_MOMENT_S


@pytest.mark.asyncio
async def test_where_answers_are_drawn_in_several_pictures_she_goes_by_the_pauses_among_them(monkeypatch):
    seat, clock = _seat(monkeypatch, [])
    for _act in range(waits.WATCHED):
        assert (await _answered(seat, clock, 0.1, 0.2, 0.6))[0] == 3
    came, took = await _answered(seat, clock, 0.1, 0.2, 0.6)
    assert came == 3 and took < 0.6 + waits.AT_REST_S


@pytest.mark.asyncio
async def test_an_answer_that_changes_more_than_any_before_is_watched_for_the_whole_rest(monkeypatch):
    seat, clock = _seat(monkeypatch, [])
    before = np.zeros((4, 4, 3))

    async def changes(much, *at):
        began = clock[0]

        async def looks():
            drawn = before.copy()
            drawn[:much] = sum(clock[0] >= began + one for one in at)
            return drawn

        seat.looks = looks
        return int((await seat.at_rest(before, began)).max())

    for _act in range(waits.WATCHED + 1):
        assert await changes(1, 0.1) == 1
    assert await changes(4, 0.1, 0.9) == 2


@pytest.mark.asyncio
async def test_an_answer_that_had_not_come_to_rest_makes_her_watch_longer(monkeypatch):
    seat, clock = _seat(monkeypatch, [])
    for _act in range(waits.WATCHED):
        await _answered(seat, clock, 0.1)
    seat.had_not_come_to_rest()
    took = [(await _answered(seat, clock, 0.1))[1] for _act in range(2 * waits.WATCHED + 1)]
    assert min(took[:-1]) >= waits.AT_REST_S and took[-1] <= 0.1 + 2 * waits.A_MOMENT_S


@pytest.mark.asyncio
async def test_one_slow_answer_is_forgotten_in_time(monkeypatch):
    seat, clock = _seat(monkeypatch, [])
    await _answered(seat, clock, 0.1)
    await _answered(seat, clock, 0.55)
    assert (await _answered(seat, clock))[1] >= 0.55
    for _act in range(waits.LATELY):
        await _answered(seat, clock, 0.05)
    assert (await _answered(seat, clock))[1] < 0.5


class _Learns:
    """A world that keeps each picture an act came to, as she would what she takes from it."""

    def __init__(self) -> None:
        self.picture, self.took, self.why = np.zeros((2, 2)), [], ""

    def acted(self, act, picture, stage, over):
        self.took.append((act.key, int(picture.max()), stage))

    def next(self):
        self.took.append("next")


@pytest.mark.asyncio
async def test_what_she_took_from_an_act_that_was_not_over_is_put_aside(monkeypatch):
    seat, clock = _seat(monkeypatch, [0.1, 5.0])

    async def words():
        return "Level 1 of 3." if clock[0] < 105.0 else "Level 2 of 3."

    seat.words, seat.squares = words, lambda drawn: drawn[..., 0]
    play = waits._Play(seat, None, stage=1, of=3)
    play.world, act = _Learns(), waits.Act("up")
    play.before = waits._Kept(_Learns(), 1.0, 100.0, stage=1)
    play.acts.append({"key": "up"})
    assert await play._came_of(act, await seat.at_rest(np.zeros((2, 2, 3)), 100.0))
    assert play.world.took == [("up", 1, 1)] and not play.stages
    clock[0] = 106.0
    assert not await play._still_as_read()
    assert play.world.took == [("up", 2, 2)] and play.stages == [1]
    assert await play._still_as_read()


def test_what_she_knew_before_the_last_act_is_worked_out_from_an_older_copy():
    first = _Learns()
    first.took.append("next")
    kept = waits._Kept(first, 1.0, 100.0, since=[(waits.Act("up"), np.ones((2, 2)), 1, False), (waits.Act("left"), np.zeros((2, 2)), 1, False)])
    assert kept.before_the_last().took == ["next", ("up", 1, 1), "next"]
    assert first.took == ["next"]


@pytest.mark.asyncio
async def test_all_she_knows_is_copied_now_and_then_and_not_before_every_act(monkeypatch):
    seat, clock = _seat(monkeypatch, [])
    copied = []

    def copy(world):
        clock[0] += 0.5
        copied.append(clock[0])
        return world

    monkeypatch.setattr(waits.copy, "deepcopy", copy)
    play = waits._Play(seat, None, stage=2)
    for _act in range(40):
        await play._keep()
        clock[0] += 1.0
    assert play.before.stage == 2 and len(copied) == 4


@pytest.mark.asyncio
async def test_a_drawing_that_is_not_there_yet_is_waited_for(monkeypatch):
    seat, clock = _seat(monkeypatch, [])

    async def looks():
        pixels = np.zeros((64, 64, 3), np.uint8)
        if clock[0] > 103.0:
            pixels[4:8, 4:8] = 200
        return pixels

    seat.looks = looks
    assert (await waits._stands_still(seat)).max() == 200


@pytest.mark.asyncio
async def test_a_page_where_nothing_is_ever_drawn_is_let_go(monkeypatch):
    seat, clock = _seat(monkeypatch, [])
    assert await waits._stands_still(seat) is None
    assert clock[0] - 100.0 <= waits.IS_DRAWN_S + 0.2


@pytest.mark.asyncio
@pytest.mark.parametrize(("for_a_stage", "acts"), [(0.0, 5), (50.0, 9)])
async def test_a_stage_she_has_ended_gives_her_its_time_for_the_next(monkeypatch, for_a_stage, acts):
    """Each act takes ten seconds and she has fifty. The fourth ends a stage, and nothing after it does."""
    from types import SimpleNamespace

    clock = [0.0]
    monkeypatch.setattr(waits, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    async def nothing(*_what):
        return True

    seat = SimpleNamespace(does=nothing, at_rest=nothing)
    world = SimpleNamespace(next=lambda: waits.Act("up"), why="", picture=np.zeros((2, 2)))
    play = waits._Play(seat, None, world=world, for_a_stage=for_a_stage)

    async def came_of(_act, _drawn):
        clock[0] += 10.0
        if len(play.acts) == 4:
            play.stages.append(4)
        return True

    play._still_as_read = play._keep = nothing
    play._came_of = came_of
    await play.on(50.0)
    assert len(play.acts) == acts


@pytest.mark.asyncio
async def test_a_look_of_another_size_is_a_change_and_no_fault(monkeypatch):
    """Where the drawing cannot be read any more she looks at a picture of the window, and on a fine screen that is twice as wide."""
    monkeypatch.setattr(waits, "AT_REST_S", 0.05)

    class Eyes:
        async def from_one_place(self):
            return np.full((128, 128, 3), 7, np.uint8)

    seat = waits.HerSeat(page=None, band=(0.0, 0.0, 1.0, 1.0), _eyes=Eyes())
    drawn = await seat.at_rest(np.zeros((64, 64, 3), np.uint8), waits.monotonic_time())
    assert drawn is not None and drawn.shape == (128, 128, 3)
    assert len(seat.answers) == 1
