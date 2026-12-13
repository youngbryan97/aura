"""A drag made without cliclick goes through the owner of her hand on the desktop, as her clicks do.

The drag fallback (core/skills/screen_pursuit_surface.py) called PyAutoGUI itself, outside the one place her hand on
the desktop is made and recorded (core/capabilities/host_automation.py), and the governance gate on main was red for
it from 23 November 2026. The pointer here is a stand-in: no test moves the real one.
"""
from __future__ import annotations

import asyncio
import sys
import types

import pytest

from core.capabilities import window_server
from core.capabilities.host_automation import get_host_automation
from core.skills import screen_pursuit_surface


def _a_pointer(made: list, fails: bool = False) -> types.ModuleType:
    pointer = types.ModuleType("pyautogui")

    def record(name):
        def call(*args, **kwargs):
            if fails:
                raise OSError("no pointer here")
            made.append((name, args, kwargs.get("_pause")))
        return call

    pointer.mouseDown, pointer.moveTo, pointer.mouseUp = record("down"), record("move"), record("up")
    return pointer


def test_the_drag_is_down_through_the_middle_and_up_without_pauses(monkeypatch) -> None:
    made: list = []
    monkeypatch.setitem(sys.modules, "pyautogui", _a_pointer(made))
    receipt = get_host_automation().drag_with_the_pointer((10, 20), (30, 60))
    assert receipt.success and receipt.action == "drag"
    assert [(name, args) for name, args, _pause in made] == [("down", (10, 20)), ("move", (20, 40)), ("move", (30, 60)),
                                                              ("up", (30, 60))]
    assert all(pause is False for _name, _args, pause in made)


def test_the_pursuits_drag_goes_through_the_owner(monkeypatch) -> None:
    made: list = []
    monkeypatch.setitem(sys.modules, "pyautogui", _a_pointer(made))
    assert screen_pursuit_surface._drag_with_pyautogui((1, 2), (3, 4))
    assert made and made[0][0] == "down"
    monkeypatch.setitem(sys.modules, "pyautogui", _a_pointer([], fails=True))
    assert not screen_pursuit_surface._drag_with_pyautogui((1, 2), (3, 4))


@pytest.mark.parametrize("delivery, fallback", [
    (window_server.DragDelivery.NOT_STARTED, True),
    (window_server.DragDelivery.INTERRUPTED, False),
])
def test_fallback_requires_that_the_native_press_was_never_attempted(monkeypatch, delivery, fallback) -> None:
    attempts = []

    async def spawn(*args, **kwargs):
        attempts.append("cliclick")
        raise FileNotFoundError

    def pyautogui(start, end):
        attempts.append("pyautogui")
        return True

    monkeypatch.setattr("core.runtime.proof_policy.proof_run_active", lambda: False)
    monkeypatch.setattr(window_server, "post_drag_delivery", lambda *args, **kwargs: delivery)
    monkeypatch.setattr("core.runtime.subprocess_gateway.get_subprocess_gateway",
                        lambda: types.SimpleNamespace(spawn_async=spawn))
    monkeypatch.setattr(screen_pursuit_surface, "_drag_with_pyautogui", pyautogui)

    assert asyncio.run(screen_pursuit_surface._drag_on_the_host((1, 2), (3, 4))) is fallback
    assert attempts == (["cliclick", "pyautogui"] if fallback else [])


def test_interrupted_fallback_releases_at_the_last_posted_point(monkeypatch) -> None:
    made: list = []
    pointer = _a_pointer(made)

    def interrupted(*args, **kwargs):
        raise OSError("pointer interrupted")

    pointer.moveTo = interrupted
    monkeypatch.setitem(sys.modules, "pyautogui", pointer)
    receipt = get_host_automation().drag_with_the_pointer((-60, 20), (30, 60))
    assert not receipt.success
    assert [(name, point) for name, point, _ in made] == [("down", (-60, 20)), ("up", (-60, 20))]
    assert window_server.cliclick_point((-60, 20)) == "=-60,20"
    assert window_server.drag_waypoints((9, 9), (12, 11)) == ((12, 11),)


def test_desktop_actions_use_the_whole_measured_display_path(monkeypatch) -> None:
    primary = (0, 0, 120, 100)
    secondary = (-100, -50, 100, 100)
    frames = [primary, secondary]
    bounds = (-100, -50, 220, 150)
    actions = []

    async def owns_surface(app, action):
        assert app == "Window with a Canvas"
        return None

    async def click(x, y):
        actions.append((x, y))
        return types.SimpleNamespace(success=True)

    async def drag(start, end):
        actions.append((start, end))
        return True

    host = get_host_automation()
    monkeypatch.setattr(window_server, "display_bounds", lambda: tuple(frames))
    monkeypatch.setattr(host, "_refuse_if_not_frontmost", owns_surface)
    monkeypatch.setattr(host, "click_at", click)
    monkeypatch.setattr(screen_pursuit_surface, "_drag_on_the_host", drag)

    async def run():
        app = "Window with a Canvas"
        assert await screen_pursuit_surface.click_normalized(0.2, 0.2, expect_app=app, bounds=bounds)
        assert await screen_pursuit_surface.carry_normalized((0.2, 0.5), (0.8, 0.5), expect_app=app, bounds=bounds)
        # Both endpoints still exist. The new layout removes a portion of their segment.
        frames[1] = (-100, -50, 95, 100)
        assert not await screen_pursuit_surface.carry_normalized(
            (0.2, 0.5), (0.8, 0.5), expect_app=app, bounds=bounds,
        )
        frames.clear()
        assert not await screen_pursuit_surface.click_normalized(0.2, 0.2, expect_app=app, bounds=bounds)

    asyncio.run(run())
    assert actions == [(-56, -20), ((-56, 25), (76, 25))]


def test_exact_coverage_distinguishes_included_from_excluded_corner() -> None:
    from core.cognition.swept_boxes import covered_segment

    # The shared point of the diagonal belongs to the upper box at its lower corner.
    assert covered_segment((0, 0), (3, 3), [((0, 0), (2, 2)), ((2, 2), (4, 4))])
    # Across the other diagonal neither adjoining box owns the corner point.
    boxes = [((0, 2), (2, 4)), ((2, 0), (4, 2))]
    assert not covered_segment((0, 4), (4, 0), boxes)
    assert not covered_segment((1, 3), (3, 1), boxes)
    assert not covered_segment((3, 1), (1, 3), boxes)


def test_a_translated_screen_segment_reuses_coverage_and_detects_a_new_gap():
    from core.cognition.swept_boxes import _relative_coverage, covered_segment

    boxes = [((0, 0), (2, 2)), ((2, 2), (4, 4))]
    assert covered_segment((0, 0), (3, 3), boxes)
    before = _relative_coverage.cache_info().hits
    shifted = [((100, -40), (102, -38)), ((102, -38), (104, -36))]
    assert covered_segment((100, -40), (103, -37), shifted)
    assert _relative_coverage.cache_info().hits == before + 2
    assert not covered_segment((100, -40), (103, -37), shifted[:1])


def test_exact_path_coverage_reuses_a_rescaled_coordinate_frame():
    from core.cognition.swept_boxes import _relative_coverage, covered_segment

    boxes = [((0, 0), (2, 3)), ((2, 3), (4, 6))]
    assert covered_segment((0, 0), (3, 4.5), boxes)
    before = _relative_coverage.cache_info().hits

    def carried(point):
        x, y = point
        return (800 + 4 * y, -12 + 8 * x)

    assert covered_segment(carried((0, 0)), carried((3, 4.5)),
                           [(carried(lo), carried(hi)) for lo, hi in boxes])
    assert _relative_coverage.cache_info().hits == before + 2
    assert not covered_segment(carried((0, 0)), carried((4, 6)),
                               [(carried(lo), carried(hi)) for lo, hi in boxes])
