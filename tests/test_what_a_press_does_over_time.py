"""What one press does over the moment after it is learned by watching, and a press that takes her clear is made.

A key held to go somewhere is a way. A key pressed to jump is a path: up, and
back down. Offline 2026-10-09 a runner whose only key was a jump was never found
to answer to it (a press that rises and falls averages to going nowhere), was
lost by the tracker each time it set off, and ran into every block.
"""
from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from core.agency.what_a_press_does import WhatAPressDoes

pytestmark = pytest.mark.unit


def _thing(number: int, kind: int, x: float, y: float, vx: float = 0.0, vy: float = 0.0, path=()) -> SimpleNamespace:
    return SimpleNamespace(number=number, kind=kind, x=x, y=y, vx=vx, vy=vy, w=10.0, h=10.0, path=deque(path))


def _pressed(presses: WhatAPressDoes, key: str, began: float, heights, hers: int | None = 1, step: float = 0.05) -> None:
    """One press of ``key`` at ``began``: thing 1 (kind 3) goes up and down by ``heights`` (pixels up, per picture)."""
    # Thing 2 has been going by at its own pace for a while: how it goes on is known, and taken out of what the press did.
    going = [(began - 0.05 * k, 200.0 + 80.0 * 0.05 * k, 100.0) for k in range(5, 0, -1)]
    presses.pressed(key, began, [_thing(1, 3, 50.0, 100.0), _thing(2, 4, 200.0, 100.0, vx=-80.0, path=going)], hers)
    for index, height in enumerate(heights, 1):
        at = began + index * step
        if index == 4:
            presses.released(key, at)
        presses.saw({1: _thing(1, 3, 50.0, 100.0 - height), 2: _thing(2, 4, 200.0 - 80.0 * index * step, 100.0, vx=-80.0)}, at)


JUMP = [10, 18, 24, 28, 30, 30, 28, 24, 18, 10, 0, 0, 0, 0, 0, 0]


def test_a_press_that_rises_and_comes_back_down_lifts_her():
    presses = WhatAPressDoes()
    for began in (0.0, 2.0):
        _pressed(presses, "space", began, JUMP)
        _pressed(presses, "left", began + 1.0, [0] * 16)
    assert presses.lifts(3, 10.0) == ["space"]
    path = presses.path("space", 3)
    assert path(0.25)[1] == pytest.approx(-30.0) and abs(path(1.0)[1]) < 1.0
    assert 0.5 < presses.lasts("space", 3) < 1.0
    # The thing going by on its own was not lifted by anything: its way is taken out of what the press did.
    assert presses.lifts(4, 10.0) == []


def test_released_motion_can_return_to_its_origin_without_waiting_for_still_frames():
    presses = WhatAPressDoes()
    presses.pressed("q", 1.0, [_thing(1, 3, 50.0, 100.0)], 1)
    heights = [8., 14., 20., 18., 12., 6., 0.]
    for index, height in enumerate(heights, 1):
        at = 1.0 + index * .1
        if index == 4:
            presses.released("q", at)
            presses.pressed("", at, [_thing(1, 3, 50.0, 100.0 - height)], 1)
        presses.saw({1: _thing(1, 3, 50.0, 100.0 - height)}, at)
        if index == 5:
            remaining, correction = presses.returning_after_release("q", 1, at)
            assert remaining == pytest.approx(.3)
            assert correction == (0., 12.)
            assert presses.returning_after_release("q", 2, at) is None
            assert presses.returning_after_release("q", 1, at + .01) is None
    assert presses.lifts(3, 10., 1) == ["q"]
    assert presses.returning_after_release("q", 1, at) is None


def test_another_press_ends_the_return_observation():
    presses = WhatAPressDoes()
    presses.pressed("q", 1.0, [_thing(1, 3, 50.0, 100.0)], 1)
    for index, height in enumerate([8., 14., 20., 18., 12., 6., 0.], 1):
        at = 1.0 + index * .1
        if index == 4:
            presses.released("q", at)
        if index == 5:
            presses.pressed("r", at, [_thing(1, 3, 50.0, 82.0)], 1)
        presses.saw({1: _thing(1, 3, 50.0, 100.0 - height)}, at)
        if index == 4:
            assert presses.returning_after_release("q", 1, at) is not None
        if index >= 5:
            assert presses.returning_after_release("q", 1, at) is None
    assert not presses.by_number.get(("q", 1))


def test_curves_that_disagree_are_not_enough_and_two_that_agree_are():
    presses = WhatAPressDoes()
    _pressed(presses, "space", 0.0, JUMP)
    _pressed(presses, "space", 2.0, [-10, -40, -80, -120, -160, -200, -240, -260, -260, -260, -260, -260, -260])
    assert presses.path("space", 3) is None
    _pressed(presses, "space", 4.0, JUMP)
    assert presses.lifts(3, 10.0) == ["space"]


def test_a_bodys_observed_curve_precedes_its_kinds_unrelated_no_op_curves():
    presses = WhatAPressDoes()
    still = [(.1, 0., 0.), (.2, 0., 0.), (.4, 0., 0.)]
    presses.curves[('a', 3)].extend([still, still])
    presses.by_number[('a', 7)].append([(.1, 0., -8.), (.2, 0., -12.), (.4, 0., 0.)])
    assert presses.lifts(3, 10., 7) == ['a']
    assert presses.numbers_it_moves(5.) == {7}
    assert presses.moves_anything(5.)
    assert not presses.entity_presses


def test_a_press_made_while_falling_is_not_read_as_a_lift():
    """A thing gaining speed is not taken to go on at the speed it had: its fall is not subtracted as its way."""
    presses = WhatAPressDoes()
    falling = [(0.0, 50.0, 60.0), (0.05, 50.0, 62.0), (0.10, 50.0, 66.0), (0.15, 50.0, 72.0)]
    for began in (0.0, 2.0):
        presses.pressed("left", began, [_thing(1, 3, 50.0, 72.0, vy=120.0, path=falling)], 1)
        for index in range(1, 12):
            presses.saw({1: _thing(1, 3, 50.0, min(100.0, 72.0 + 8.0 * index))}, began + index * 0.05)
    assert presses.lifts(3, 10.0) == []


def test_a_sudden_move_is_followed_as_the_same_thing():
    from core.perception.what_moves_in_the_picture import WhatMoves

    moves = WhatMoves()
    picture = np.full((240, 320, 3), 40, np.uint8)
    followed = []
    for frame in range(30):
        shown = picture.copy()
        y = 180 if frame < 20 else max(8, 180 - 30 * (frame - 19))
        shown[y:y + 16, 60:76] = (230, 210, 40)
        moves.see(shown, frame * 0.05)
        scale = moves.shape[1] / 320
        at = (68 * scale, (y + 8) * scale)
        nearest = min(moves.things.values(), key=lambda t: (t.x - at[0]) ** 2 + (t.y - at[1]) ** 2, default=None)
        if frame >= 18 and nearest is not None:
            followed.append(nearest.number)
    assert len(set(followed)) == 1, followed


@pytest.mark.asyncio
async def test_a_runner_learns_her_jump_and_clears_what_runs_at_her():
    playwright_api = pytest.importorskip("playwright.async_api")
    from core.agency.playing_as_it_happens import play_as_it_happens
    from core.capabilities.phantom_browser import _chromium_graphics_arguments
    from core.perception.what_the_pixels_show import recognize_text
    from tools.measure_playing_as_it_happens import WORLDS, _Page

    async with playwright_api.async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch(headless=True, args=_chromium_graphics_arguments())
        except Exception as why:  # noqa: BLE001 - no engine installed here
            pytest.skip(f"no browser engine: {why}")
        try:
            page = await browser.new_page(viewport={"width": 800, "height": 600})
            await page.goto(f"file://{WORLDS / 'jump.html'}?start=1&seed=3")
            box = await page.locator("canvas").bounding_box()
            eyes = _Page(page, (box["x"], box["y"], box["width"], box["height"]))
            said: list[str] = []
            keep: dict = {}
            rules = " ".join(await page.evaluate("__world.game.rules"))
            await play_as_it_happens(eyes.look, eyes, keys=["space", "left", "right", "up"], seconds=35.0,
                                     say=said.append, told=rules, read_words=recognize_text, keep=keep)
        finally:
            await browser.close()
    hers, presses = keep["hers"], keep["presses"]
    # Learned: a press of space made to clear what came at her, or space known at the end to lift the thing that is hers
    # then (which thing that is may have been found afresh since).
    cleared_with_it = any("lifts me clear" in line for line in said)
    assert cleared_with_it or "space" in presses.lifts(hers.kind, 11.0, hers.number), said


def test_a_kind_not_yet_met_is_judged_by_the_kind_most_like_it():
    """Each block a runner meets may be numbered a new kind; the next is judged by what the last cost her."""
    from core.agency.what_meeting_things_does import AVOID, MEET, WhatMeetingDoes

    meeting = WhatMeetingDoes()
    meeting._looks = {5: ((200, 40, 40), 100.0), 7: ((205, 45, 38), 110.0), 9: ((40, 200, 40), 100.0)}
    kept = meeting.evidence[5]
    kept.touched = kept.touches_settled = kept.immediate = 2
    kept.touch_sum = -2.0
    assert meeting.stance(5) == AVOID
    assert meeting.stance(7) == AVOID
    assert meeting.stance(9) == MEET
