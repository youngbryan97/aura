"""Someone who takes the machine while she plays a game of her own practice has the screen while they use it, and she
goes on once they have finished with it (core/cognition/when_someone_has_finished_with_it.py,
core/agency/playing_pieces_by_kind.py, core/skills/screen_pursuit_board_of_pieces.py).

Bryan, 3 December 2026, after she left a game the moment he touched the mouse: "My using the mouse/window for a sec
isnt a reason to abandon an active task." Her practice still begins only after a quarter of an hour with nobody at the
machine, and work somebody asked for still has the game left to it.
"""
from __future__ import annotations

import asyncio

import pytest

import core.agency.playing_pieces_by_kind as playing
from core.cognition.when_someone_has_finished_with_it import TheirUse
from tests.fixtures.a_board_application import BoardApplication
from tests.fixtures.a_game_of_pieces_to_learn import NOBODYS_GAME

pytestmark = pytest.mark.unit


class _Machine:
    """A machine touched at given moments, on a clock that moves only when the wait sleeps."""

    def __init__(self, touched_at: list[float]) -> None:
        self.now = touched_at[0]
        self.touched_at = sorted(touched_at)

    def clock(self) -> float:
        return self.now

    def quiet_for(self) -> float:
        last = max((t for t in self.touched_at if t <= self.now), default=float("-inf"))
        return self.now - last

    async def sleep(self, seconds: float) -> None:
        self.now += seconds


def _waited(use: TheirUse, machine: _Machine, *, until: float, given_up=None) -> tuple[bool, float]:
    back = asyncio.run(use.finished(machine.quiet_for, until=until, given_up=given_up, every_s=0.1,
                                    clock=machine.clock, sleep=machine.sleep))
    return back, machine.now


def _in_use(began: float, ended: float) -> list[float]:
    """A hand on the mouse: the hardware reports input every twentieth of a second while it moves."""
    return [round(began + 0.05 * n, 2) for n in range(int(round((ended - began) / 0.05)) + 1)]


def test_a_moments_use_is_waited_out_for_about_as_long_as_it_lasted() -> None:
    machine = _Machine(_in_use(0.0, 1.0))
    back, at = _waited(TheirUse(), machine, until=60.0)
    assert back
    # Quiet as long as the second they were at it, and not much more.
    assert 2.0 <= at <= 2.3


def test_a_pause_in_their_use_lengthens_the_quiet_she_waits_for() -> None:
    use = TheirUse()
    # Two seconds' use, a pause of one, and half a second more: the pause is seen, and the use is waited out from its
    # last touch for as long as it lasted from its first.
    machine = _Machine([*_in_use(0.0, 2.0), *_in_use(3.0, 3.5)])
    back, at = _waited(use, machine, until=60.0)
    assert back
    assert use.longest_pause_s >= 0.9
    assert at - 3.5 >= 3.4


def test_a_quiet_they_break_before_she_acts_again_was_a_pause() -> None:
    use = TheirUse()
    machine = _Machine([*_in_use(0.0, 0.5), *_in_use(3.0, 3.2)])
    back, at = _waited(use, machine, until=60.0)
    assert back and at < 3.0
    went_on_after = use.went_on_after_s
    # They are back before she has acted again: the quiet she went on after is a pause of theirs.
    machine.now = 3.0
    back, at = _waited(use, machine, until=60.0)
    assert back
    assert use.longest_pause_s >= went_on_after
    assert at - 3.2 >= went_on_after


def test_a_quiet_she_acted_in_was_their_leaving() -> None:
    use = TheirUse()
    machine = _Machine(_in_use(0.0, 0.5))
    assert _waited(use, machine, until=60.0)[0]
    use.acted()
    machine.touched_at += _in_use(30.0, 30.2)
    machine.now = 30.0
    assert _waited(use, machine, until=60.0)[0]
    # Someone back half a minute after she went on and acted is a new visit, not a pause in the last.
    assert use.longest_pause_s < 1.0


def test_the_pauses_seen_are_kept_for_the_next_visit() -> None:
    use = TheirUse(longest_pause_s=5.0)
    back, at = _waited(use, _Machine(_in_use(0.0, 0.2)), until=60.0)
    assert back and at >= 5.2


def test_work_somebody_asked_for_is_not_waited_out() -> None:
    back, _ = _waited(TheirUse(), _Machine(_in_use(0.0, 0.2)), until=60.0, given_up=lambda: True)
    assert not back


def test_a_use_that_outlasts_the_time_she_was_given_ends_the_wait() -> None:
    machine = _Machine(_in_use(0.0, 60.0))
    back, at = _waited(TheirUse(), machine, until=10.0)
    assert not back and at >= 10.0


def _a_game_someone_touches(monkeypatch, screen_comes_back: bool) -> tuple[dict, list[str], list[int]]:
    monkeypatch.setattr(playing, "STILL_S", 0.02)
    monkeypatch.setattr(playing, "OFFERS_SHOW_S", 0.01)
    monkeypatch.setattr(playing, "WAITS_FOR_THE_FIRST_MOVE_S", 1.0)
    monkeypatch.setattr(playing._Rehearsing, "start", lambda self, pool, family: None)
    app = BoardApplication(NOBODYS_GAME, seed=5)
    said: list[str] = []
    waits: list[int] = []

    def still_hers() -> bool:
        # Someone touches the machine after her second move, once.
        return not (len(app.made) >= 2 and not waits)

    async def screen_back() -> bool:
        waits.append(len(app.made))
        return screen_comes_back

    async def run() -> dict:
        seat = playing.a_board_of_two_sides_at_its_start(app.draw())
        assert seat is not None
        stop = asyncio.Event()
        answering = asyncio.create_task(app.answers(stop))
        try:
            return await playing.play_pieces_by_kind(seat, app.look, app.click, seconds=8.0, say=said.append,
                                                     thinks_s=0.1, still_hers=still_hers, screen_back=screen_back)
        finally:
            stop.set()
            await answering

    return asyncio.run(run()), said, waits


def test_her_game_goes_on_once_they_have_finished(monkeypatch) -> None:
    came, said, waits = _a_game_someone_touches(monkeypatch, screen_comes_back=True)
    assert waits == [2]
    assert came["ended"] != "someone came to the machine"
    # Nothing made while they had the screen, and the game went on after it.
    assert came["moves"] > 2
    assert not any("left the screen to them" in line for line in said)


def test_her_game_is_left_where_the_screen_does_not_come_back(monkeypatch) -> None:
    came, said, waits = _a_game_someone_touches(monkeypatch, screen_comes_back=False)
    assert waits == [2]
    assert came["ended"] == "someone came to the machine"
    # Her first move and theirs, then the screen was theirs: nothing of hers after.
    assert came["moves"] == 1
    assert any("left the screen to them" in line for line in said)
