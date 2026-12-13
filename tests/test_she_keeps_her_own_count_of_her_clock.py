"""She keeps her own count of her clock, and reads it while it stands, on their time.

LIVE 21 November 2026, game 16 against Stockfish: reading her clock took half a second of every turn, on her clock, and
by her thirtieth move her turns had a second and a half to think in. A clock read once says what it will show next from
what she does: her turn's time comes off it, and what each move adds besides (time a game gives back after a move, the
moment it takes her to see theirs) is learned from the next reading. She reads it again only when her count may have
drifted by more than a turn's share, and then while it stands still on their time.
"""
from __future__ import annotations

import asyncio
import time

import core.agency.playing_pieces_by_kind as playing
from core.agency.pieces_by_their_kind import FIRST, Move, outcome
from core.agency.searching_by_kind import search
from core.cognition.keeping_her_own_count import KeptCount
from tests.fixtures.a_board_application import BoardApplication
from tests.fixtures.a_game_of_pieces_to_learn import NOBODYS_GAME


def test_what_each_step_adds_that_she_did_not_count_is_learned() -> None:
    count = KeptCount()
    count.read(100.0)
    shown = 100.0
    for _ in range(6):
        shown += -3.0 + 2.0  # her turn took three seconds, and the instrument gave two back
        count.step(-3.0)
        count.read(shown)
    assert abs(count.per_step - 2.0) < 1e-9
    count.step(-3.0)
    assert abs(count.value - (shown - 1.0)) < 1e-9


def test_she_reads_again_only_when_her_count_may_be_off_by_more_than_she_can_afford() -> None:
    count = KeptCount()
    assert count.must_read(1.0), "with no count she reads"
    count.read(60.0)
    count.step(-2.0)
    assert count.must_read(1.0), "one reading has not shown what a step misses"
    for shown, change in ((57.9, -2.0), (55.8, -2.0), (53.8, -2.0)):
        count.read(shown)
        count.step(change)
    assert not count.must_read(1.0)
    for _ in range(40):
        count.step(-0.5)
    assert count.must_read(1.0), "steps enough since the last reading and her count may have drifted"


def test_a_clock_read_in_whole_seconds_teaches_what_each_turn_misses() -> None:
    # LIVE 22 November 2026, game 17: her clock read 98.0 s where her count said 104.5 s. A clock shown in whole seconds
    # misses by up to half of one at every reading, and what she learned a turn misses was each reading's miss alone.
    import random

    rng = random.Random(1)
    shown, count = 180.0, KeptCount()
    count.read(round(shown))
    worst, reads = 0.0, 0
    for _ in range(60):
        took = 2.6 + rng.uniform(-0.3, 0.3)
        # Her turn, and a third of a second before she sees their move that her count does not know of.
        shown -= took + 0.33
        count.step(-took)
        worst = max(worst, abs(count.value - shown))
        if count.must_read(max(shown, 1.0) / 30):
            count.read(round(shown))
            reads += 1
    assert abs(count.per_step + 0.33) < 0.05, count.per_step
    assert worst < 1.5, worst
    # Read on one turn in four at most: the rest go by her count.
    assert reads <= 15, reads


class _ClockedApplication(BoardApplication):
    """Her clock runs while it is her turn and stands while it is theirs, and gives back half a second after each of
    her moves. Each reading is counted, with whether her clock was running as it was read. The other side thinks
    somewhere else, as another program does, so she can look at the board while it thinks.

    Their move lands on the board as she next looks, and her clock starts then. Made anywhere between her looks, an
    answer that always took 0.6 s fell at the same place among them each move: she saw it about 0.1 s after it landed
    on the first few moves of a game and about 0.2 s after on most later ones. Her count learned the first lag and
    missed a tenth of a second on every later move she did not read. In eight runs on 24 November 2026 it drifted by
    up to 0.5 s before a reading caught it, and a run that failed read 10.54 s against the clock's 9.70 s. The time she
    takes to see a move once it has landed is still hers to learn: the look that sees it stand, and reading it."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.left = 9.0
        self.running_since: float | None = time.monotonic()
        self.reads_on_her_time = 0
        self.reads_on_theirs = 0
        #: Their answer, found and waiting for her next look to land on the board.
        self.answer: Move | None = None

    async def look(self):
        await asyncio.sleep(0.005)
        if self.answer is not None:
            self.make(self.answer)
            self.answer = None
        return self.draw()

    def shows(self) -> float:
        running = time.monotonic() - self.running_since if self.running_since is not None else 0.0
        return round(self.left - running, 1)

    def make(self, move) -> None:
        hers = self.position.turn == FIRST
        super().make(move)
        if hers and self.running_since is not None:
            self.left -= time.monotonic() - self.running_since
            self.left += 0.5
            self.running_since = None
        elif not hers:
            self.running_since = time.monotonic()

    async def answers(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            await asyncio.sleep(0.02)
            if self.position.turn != FIRST and self.answer is None and not outcome(self.family, self.position):
                await asyncio.sleep(self.answers_in_s)
                # By a count of positions, not the clock: the same answer every time, however loaded the machine.
                found = search(self.family, self.position, seconds=0.01, nodes=2_000)
                self.answer = found.move

    async def clock(self) -> float:
        await asyncio.sleep(0.05)
        if self.running_since is not None:
            self.reads_on_her_time += 1
        else:
            self.reads_on_theirs += 1
        return self.shows()


def test_her_clock_is_read_on_their_time(monkeypatch) -> None:
    monkeypatch.setattr(playing, "STILL_S", 0.02)
    monkeypatch.setattr(playing, "OFFERS_SHOW_S", 0.01)
    monkeypatch.setattr(playing, "WAITS_FOR_THE_FIRST_MOVE_S", 0.2)
    monkeypatch.setattr(playing._Rehearsing, "start", lambda self, pool, family: None)
    monkeypatch.setattr(playing._Rehearsing, "moves_left", lambda self, made: 30)
    # Her searches by a count of positions too: under load a search by time looked less deep and lost in five moves
    # one run in four, on main as on changes to her rules (23 November 2026).
    import core.agency.searching_by_kind as searching

    by_time = searching.search
    monkeypatch.setattr(searching, "search", lambda family, position, **how: by_time(
        family, position, **{**how, "nodes": 20_000, "threads": 1, "soft": None}))
    app = _ClockedApplication(NOBODYS_GAME, seed=5, answers_in_s=0.6)
    counts: list[KeptCount] = []
    real_read = playing._read_her_clock_while_it_stands

    async def watched(clock, rehearsing, game):
        counts.append(game.count)
        await real_read(clock, rehearsing, game)

    monkeypatch.setattr(playing, "_read_her_clock_while_it_stands", watched)

    # A move of theirs she could not yet have known has her ask the clock whose turn it is, two readings a second apart,
    # and after it her count may be off by more than a turn's share, with no wait of theirs gone by to read it in.
    # Whether this game holds one is up to what she plays.
    asked_whose_turn = []
    real_whose = playing._whose_turn_by_the_clock

    async def whose(clock):
        before = app.reads_on_her_time
        turn = await real_whose(clock)
        asked_whose_turn.append(app.reads_on_her_time - before)
        return turn

    monkeypatch.setattr(playing, "_whose_turn_by_the_clock", whose)

    async def run() -> dict:
        seat = playing.a_board_of_two_sides_at_its_start(app.draw())
        assert seat is not None
        stop = asyncio.Event()
        answering = asyncio.create_task(app.answers(stop))
        try:
            return await playing.play_pieces_by_kind(seat, app.look, app.click, seconds=14.0, thinks_s=0.1,
                                                     clock=app.clock)
        finally:
            stop.set()
            await answering

    came = asyncio.run(run())
    hers = came["moves"]
    assert hers >= 6, came
    # Read on her own time once, where she had no count to begin from.
    assert app.reads_on_her_time - sum(asked_whose_turn) <= 1 + len(asked_whose_turn), (
        app.reads_on_her_time, app.reads_on_theirs, asked_whose_turn)
    # At most once while each answer of theirs is awaited.
    assert app.reads_on_theirs <= hers
    # Her count is where the clock stood when it last stopped or began again, within a look's lag.
    count = counts[-1]
    assert count.value is not None
    assert abs(count.value - app.left) < 0.5, (count.value, app.left)
