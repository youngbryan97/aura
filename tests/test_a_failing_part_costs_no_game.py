"""A part of her player that fails costs her what it would have told, and never the world she is in."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from core.agency import a_world_that_waits as player
from core.agency.a_world_seen_in_parts import WorldSeenInParts
from core.agency.a_world_that_waits import Act, WorldThatWaits
from core.agency.going_on_with_enough import GoesOnWithEnough
from core.skills import playing_what_waits
from tests.fixtures.worlds_that_wait import THING, WORLDS, Waits

ACTS = 200


def _plays(name: str, faults: list[str]) -> tuple[bool, int]:
    world = WORLDS[name]()
    her = WorldSeenInParts(keys=world.keys, presses=world.presses, tells=lambda fault, _where: faults.append(str(fault)))
    her.see(world.draw(), 0)
    while not world.won and world.acts < ACTS and (act := her.next()) is not None:
        world.act(act.key, act.at)
        if world.won:
            break
        her.acted(act, world.draw(), world.stage, world.over)
        if world.over:
            world.act("restart")
            her.see(world.draw(), world.stage)
    return world.won, world.acts


@pytest.fixture
def faults() -> list[str]:
    return []


def test_what_fails_as_she_plays_a_page_is_on_her_record(monkeypatch: pytest.MonkeyPatch) -> None:
    told: list[tuple[str, str]] = []
    monkeypatch.setattr(playing_what_waits, "record_degradation", lambda part, fault, **_more: told.append((part, str(fault))))
    her = copy.deepcopy(playing_what_waits._Play(None, None).world)
    her.tells(IndexError("a look that fails"), "a look")
    her.world.tells(ValueError("an act that cannot be read"), "an act")
    assert told == [("a_world_that_waits", "a look that fails"), ("a_world_that_waits", "an act that cannot be read")]


def test_who_plays_without_a_page_finds_it_in_the_log(caplog: pytest.LogCaptureFixture) -> None:
    WorldSeenInParts(keys=()).world.tells(IndexError("a look that fails"), "a look")
    assert "goes on without a look" in caplog.text and "a look that fails" in caplog.text


def test_a_look_that_fails_is_passed_over(monkeypatch: pytest.MonkeyPatch, faults: list[str]) -> None:
    def fails(_her: object) -> None:
        raise IndexError("a look that fails")

    fails.__name__ = "_do_what_swung_something"
    monkeypatch.setattr(player.WorldThatWaits, "_do_what_swung_something", fails)
    won, _acts = _plays("push", faults)
    assert won
    assert set(faults) == {"a look that fails"}


def test_an_act_that_cannot_be_read_is_looked_at_afresh(monkeypatch: pytest.MonkeyPatch, faults: list[str]) -> None:
    reads, calls = GoesOnWithEnough.acted, []

    def now_and_then(her: GoesOnWithEnough, act: player.Act, picture: np.ndarray, stage: int, over: bool = False) -> object:
        calls.append(act.key)
        if len(calls) == 5:
            raise ValueError("an act that cannot be read")
        return reads(her, act, picture, stage, over)

    monkeypatch.setattr(GoesOnWithEnough, "acted", now_and_then)
    won, _acts = _plays("push", faults)
    assert won
    assert faults == ["an act that cannot be read"]


def test_nothing_fails_where_nothing_is_wrong(faults: list[str]) -> None:
    assert _plays("push", faults)[0]
    assert faults == []


class TwelfthTime(Waits):
    """Nothing here says that the door opens at the twelfth push on it."""

    keys = ("up", "down", "left", "right")
    maps = ("##### #@.D# #####",)
    colours = {**Waits.colours, "D": THING}

    def begun(self) -> None:
        self.pushed = 0

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) == "D":
            self.pushed += 1
            return self.pushed == 12
        if self.at(to) != "#":
            self.her = to
        return False


def test_she_does_not_stop_while_there_is_time(monkeypatch: pytest.MonkeyPatch, faults: list[str]) -> None:
    monkeypatch.setitem(WORLDS, "twelfth", TwelfthTime)
    won, acts = _plays("twelfth", faults)
    assert won or acts >= ACTS


def test_a_look_that_asks_for_a_key_she_does_not_have_is_passed_over(faults: list[str]) -> None:
    her = WorldThatWaits(keys=("left",), presses=True)
    her.tells = lambda fault, _where: faults.append(str(fault))
    asked = [her._looked(lambda act=act: act) for act in (Act("press"), Act("press", (2, 3)), Act("left"), Act("restart"))]
    assert asked == [None, Act("press", (2, 3)), Act("left"), Act("restart")]
    assert faults == ["press is no key of hers"]


def _hops(her_at: int, it_at: int) -> np.ndarray:
    """A corridor with her in it, and a thing that hops on a place whenever anything is pressed."""
    picture = np.zeros((12, 30), int)
    picture[3], picture[8], picture[10, 28] = 5, 5, 6
    picture[5:7, her_at:her_at + 2] = 2
    picture[5:7, it_at:it_at + 2] = [[7, 4], [4, 7]]
    return picture


def test_what_goes_when_she_presses_is_not_asked_after_by_a_press_of_nothing(faults: list[str]) -> None:
    """LIVE 26 December 2026: a thing had moved as she clicked. She went elsewhere to do the same again with a click that had no place,
    the page took no such act, and the game was over for her after two of its forty-eight minutes."""
    her, her_at, it_at = WorldThatWaits(keys=("left", "right"), presses=True), 2, 12
    her.tells = lambda fault, _where: faults.append(str(fault))
    her.see(_hops(her_at, it_at), 0)
    for _act in range(30):
        act = her.next()
        assert act is not None and (act.at is not None or act.key in her.keys)
        if act.at is not None:
            it_at = 12 + (it_at - 10) % 14
        else:
            her_at = min(max(her_at + {"left": -2, "right": 2}[act.key], 0), 10)
        her.acted(act, _hops(her_at, it_at), 0)
    assert faults == []
