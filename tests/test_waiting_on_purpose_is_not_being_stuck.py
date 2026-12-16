"""Waiting on purpose is not being stuck, and a game she was playing is played on when she cannot think what next.

LIVE 2026-10-10 she read a game's instructions as they played, pressing nothing, and her run was ended as having no
move available three looks in; then, her model busy, the answer to "what next" was refused and she closed the game.
"""
from __future__ import annotations

import pytest

from core.skills.fluid_executor import WAITING, FluidExecutor

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_a_decision_that_waits_does_not_end_the_run_as_stuck():
    looks = {"n": 0}

    async def observe():
        looks["n"] += 1
        return looks["n"]

    async def decide(seen):
        return WAITING if seen <= 8 else None          # eight looks of a lesson playing, then nothing to do

    receipt = await FluidExecutor(stall_window=3).pursue("play", observe=observe, decide=decide,
                                                         is_satisfied=lambda seen: False, max_cycles=50, max_seconds=5)
    assert looks["n"] == 11 and receipt.outcome == "no_move_available"     # stuck only after the waiting was done


def test_a_game_she_has_been_playing_and_not_finished_is_played_on_without_asking_what_next():
    from core.skills import sovereign_browser_drawing as drawing

    url = "https://example.org/details/a-game"
    goal = "Go to it and play the game until you win."
    assert drawing.played_first({"url": url}, goal) is None             # never played here: nothing to go on with
    drawing._PLAYED_HERE.add(drawing._address(url))
    try:
        for _ in range(drawing.PLAY_ON_AT_MOST):
            on = drawing.played_first({"url": url}, goal)
            assert on["resolved_actions"][0]["selector"] == drawing.DRAWING and not on["done"]
        assert drawing.played_first({"url": url}, goal) is None         # gone back to as often as it is
    finally:
        drawing._PLAYED_HERE.discard(drawing._address(url))
        drawing._PLAYED_ON.pop(drawing._address(url), None)


def test_left_alone_on_one_moving_screen_she_is_not_left_alone_on_the_next():
    """LIVE 2026-10-10 PLAY led from an animated menu into a boat game, which played itself to GAME OVER in the quiet
    she had been left in on the menu."""
    from core.skills.screen_pursuit_as_it_happens import _a_different_screen

    menu = "BONUS ITEMS Grab the rainbow monkeys to get bonuses PLAY"
    assert not _a_different_screen("BONuS ITEMS Grab the rainbow monkeys to get bonuses PLAY", menu)   # read again
    assert _a_different_screen("SCORE 0 LIVES 3", menu)                                              # the game
    assert _a_different_screen("", menu)                                                             # wordless play


@pytest.mark.parametrize(("label", "read"), [("GAME", True), ("OVER", True), ("YOUR SCORE", True), ("You Win!", True),
                                             ("CONTINUE", False), ("NEW GAME", False), ("PLAY AGAIN", False)])
def test_what_an_end_announces_is_read_and_a_way_on_from_it_is_pressed(label, read):
    from core.language.a_way_on import how_much_it_leads_on

    assert (how_much_it_leads_on(label) < 0.7) is read


def test_a_screen_found_no_well_is_not_watched_again_with_the_same_pixels_before_expiry(monkeypatch):
    """LIVE-like 2026-10-11 a scrapbook's page was watched for eight seconds, for a well, before every click on it."""
    import asyncio
    from types import SimpleNamespace

    import numpy as np

    import core.agency.playing_a_well as wells
    import core.skills.screen_pursuit_as_it_happens as pursuit

    watched = []

    async def no_well(look, known=None, seen=None):
        watched.append(1)
        return None

    async def look():
        return np.zeros((10, 10, 3), dtype=np.uint8), 100.0

    monkeypatch.setattr(wells, "a_well_with_a_piece_coming_down", no_well)
    reflexes = SimpleNamespace(no_well_here=False, keep={}, look=look, words=[], said_now="A LIBRARY NEW PHOTO",
                               waited_at_a_well=0.0)
    assert not asyncio.run(pursuit._played_a_well(reflexes, 100.0))
    reflexes.said_now = "A LIBRARY NEW PH0TO"                    # read a little differently; pixels unchanged
    assert not asyncio.run(pursuit._played_a_well(reflexes, 104.0))
    assert len(watched) == 1
    asyncio.run(pursuit._played_a_well(reflexes, 113.0))                            # the rejection has expired
    assert len(watched) == 2


@pytest.mark.parametrize(("said", "in_time"), [
    ("TAKE AIM WITH YOUR MOUSE AND CLICK TO THROW. DODGE FOOD BY PRESSING THE SPACE BAR.", True),
    ("Move the mouse to control your boat. Click the mouse button to hit enemies with your yo-yo.", True),
    ("Catch the falling eggs in your basket.", True),
    ("Click on a piece, then click where you want it to go.", False),
    ("Use your imagination to make the craziest scenes you can think of.", False),
])
def test_a_place_whose_words_put_her_in_a_situation_played_in_time_is_known_so_before_it_is_seen_to_move(said, in_time):
    """Offline 2026-10-11 a food fight whose opponent rose from behind the tables now and then was watched still,
    played with arrows a move at a time, and lost in thirty seconds."""
    from core.skills.screen_pursuit_as_it_happens import _played_in_time

    assert _played_in_time(said) is in_time


@pytest.mark.parametrize("label", ["TRY THIS LEVEL AGAIN", "Next Level", "NEXT LEVEL >", "Replay Level", "Retry level"])
def test_a_way_on_to_a_level_again_or_the_next_is_a_way_on(label):
    """Offline 2026-10-11 a painting game's "TRY THIS LEVEL AGAIN" was read as no way on, and its end screen never left."""
    from core.language.a_way_on import how_much_it_leads_on

    assert how_much_it_leads_on(label) > 1.0
