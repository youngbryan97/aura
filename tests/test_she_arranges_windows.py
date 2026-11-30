"""She puts windows where she wants them, her own among them, and says where they went and not where she meant.

Bryan, 29 November 2026: "adjust her own window and the window of the thing to fit". Every window here is made up, and
none on anybody's screen is moved.
"""
from __future__ import annotations

import asyncio
import dataclasses

import pytest

from core.capabilities import placing_windows as placing
from core.capabilities import window_server
from core.capabilities.window_server import Window
from core.skills.arranging_windows import ArrangeWindowsSkill

pytestmark = pytest.mark.unit

SCREEN = (0.0, 25.0, 1600.0, 900.0)


def _window(number: int, owner: str, title: str = "", at=(10.0, 40.0, 500.0, 400.0), layer: int = 0) -> Window:
    return Window(number, owner, 100 + number, title, *at, layer, True)


@pytest.fixture
def screen(monkeypatch):
    """A screen of made-up windows, each of which goes where it is put unless it will not be made so small."""
    held = {one.number: one for one in (
        _window(1, "Python", "Aura"), _window(2, "Maps", "Harbour"), _window(3, "Notes", "Shopping", at=(700.0, 40.0, 300.0, 300.0)))}
    least: dict[int, float] = {}
    moved: list[int] = []

    def place(window: Window, area) -> bool:
        left, top, width, height = area
        moved.append(window.number)
        held[window.number] = dataclasses.replace(held[window.number], left=left, top=top,
                                                  width=max(width, least.get(window.number, 0.0)), height=height)
        return True

    def windows(**_how):
        return tuple(held.values())

    monkeypatch.setattr(placing, "windows", windows)
    monkeypatch.setattr(window_server, "windows", windows)
    monkeypatch.setattr(placing, "place", place)
    monkeypatch.setattr(placing, "usable_area_holding", lambda *_at: SCREEN)
    monkeypatch.setattr(placing, "COMES_TO_REST_S", 0.0)
    return held, least, moved


def _arrange(*windows):
    return asyncio.run(ArrangeWindowsSkill().execute({"windows": list(windows)}, {}))


def test_hers_and_what_she_shows_go_side_by_side(screen):
    held, _least, _moved = screen
    came = _arrange({"window": "", "width": 0.5}, {"window": "Maps", "left": 0.5, "width": 0.5})
    assert came["ok"], came
    assert held[1].bounds == (0, 25, 800, 900) and held[2].bounds == (800, 25, 800, 900)
    assert [one["was_at"] for one in came["windows"]] == [[10, 40, 500, 400], [10, 40, 500, 400]], "so they can be put back"


def test_any_number_go_anywhere(screen):
    held, _least, moved = screen
    came = _arrange({"window": "Notes", "left": 0.75, "width": 0.25, "height": 0.5}, {"window": "Harbour", "width": 0.75},
                    {"window": "Aura", "left": 0.75, "top": 0.5, "width": 0.25, "height": 0.5})
    assert came["ok"] and moved == [3, 2, 1], "the last is in front"
    assert held[3].bounds == (1200, 25, 400, 450) and held[1].bounds == (1200, 475, 400, 450)


def test_one_that_will_not_be_made_so_small_is_not_said_to_be_there(screen):
    _held, least, _moved = screen
    least[2] = 900.0
    came = _arrange({"window": "", "width": 0.5}, {"window": "Maps", "left": 0.5, "width": 0.5})
    assert not came["ok"] and "Maps" in came["error"] and "Python" not in came["error"]
    assert [one["there"] for one in came["windows"]] == [True, False] and came["windows"][1]["is_at"][2] == 900


def test_where_one_is_not_open_none_is_moved(screen):
    _held, _least, moved = screen
    came = _arrange({"window": "", "width": 0.5}, {"window": "Chess", "left": 0.5, "width": 0.5})
    assert not came["ok"] and "Chess" in came["error"] and moved == []


@pytest.mark.parametrize("windows", [
    [], [{"window": "Maps", "left": 0.6, "width": 0.5}], [{"window": "Maps", "width": 0.0}], [{"window": "Maps", "left": -0.1}],
    [{"window": "Maps"}, {"window": "Harbour"}],
])
def test_an_arrangement_that_makes_no_sense_moves_nothing(screen, windows):
    _held, _least, moved = screen
    assert not _arrange(*windows)["ok"] and moved == []


def test_a_window_is_told_from_others_of_its_application_by_where_it_is():
    def seen(title, frame):
        return placing._Seen(object(), title, frame)

    one, other = seen("", (0.0, 0.0, 400.0, 300.0)), seen("", (500.0, 0.0, 400.0, 300.0))
    assert placing._which(_window(9, "Maps", at=(501.0, 2.0, 400.0, 300.0)), [one, other]) is other
    assert placing._which(_window(9, "Maps", at=(900.0, 900.0, 10.0, 10.0)), [one, other]) is None, "neither is it"
    named = seen("Harbour", (0.0, 0.0, 400.0, 300.0))
    assert placing._which(_window(9, "Maps", "Harbour", at=(0.0, 0.0, 400.0, 300.0)), [one, named]) is named
    twins = [seen("Harbour", (0.0, 0.0, 400.0, 300.0)), seen("Harbour", (0.0, 0.0, 400.0, 300.0))]
    assert placing._which(_window(9, "Maps", "Harbour", at=(0.0, 0.0, 400.0, 300.0)), twins) is None, "it could be either"


def test_her_own_window_is_never_somebody_elses_page_of_that_name(screen):
    held, _least, _moved = screen
    assert placing.the_window("").number == placing.the_window("Aura").number == 1
    held[1] = dataclasses.replace(held[1], owner="Safari")
    assert placing.her_window() is None


def test_it_is_a_use_of_somebodys_screen():
    assert ArrangeWindowsSkill.effect_scope == "foreground_desktop_control"
