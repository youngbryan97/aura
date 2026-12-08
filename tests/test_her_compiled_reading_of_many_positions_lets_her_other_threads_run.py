"""Her compiled board lets go of Python's lock while it reads many positions, so her other threads run meanwhile
(rust_extensions/aura_board_search).

LIVE 8 December 2026 her event loop was held 21.2 s at the end of a practice round. Before each fit her practice gives
every position she keeps her first look as it is now, 100,000 of them in 23.3 s, and the compiled call held Python's
lock all that time: another thread of hers waited 22.1 s of it. With the lock let go the same call let that thread wait
0.3 s at most. Her searches already let it go. Reading many positions by one judgement is the same kind of work.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable

import pytest

from core.agency.searching_by_kind import _compiled, described, first_weights, placed
from tests.fixtures.a_game_of_pieces_to_learn import CHESS, from_fen

#: A position with takes to settle, so each reading does some work.
MIDDLE = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq -"

#: The least time a reading must take before a second thread's wait can tell a held lock from one let go.
LONG_ENOUGH = 0.5


def _ticking(stop: threading.Event, waits: list[float]) -> None:
    """A second Python thread: it wakes every 5 ms and keeps how long each wake took to come."""
    last = time.monotonic()
    while not stop.is_set():
        time.sleep(0.005)
        now = time.monotonic()
        waits.append(now - last)
        last = now


def _the_longest_wait_beside(read: Callable[[int], object]) -> tuple[float, float]:
    """How long ``read`` of enough positions took, and the longest a second Python thread waited meanwhile. The number
    of positions doubles until the reading takes ``LONG_ENOUGH``, so the test means the same on a faster machine."""
    count = 256
    while True:
        waits: list[float] = []
        stop = threading.Event()
        ticker = threading.Thread(target=_ticking, args=(stop, waits))
        ticker.start()
        began = time.monotonic()
        read(count)
        took = time.monotonic() - began
        stop.set()
        ticker.join()
        if took >= LONG_ENOUGH or count >= 1 << 19:
            return took, max(waits, default=took)
        count *= 2


def _engine():
    engine = _compiled()
    if engine is None or not hasattr(engine, "seen_as_practice_sees"):
        pytest.skip("her compiled board is not built here")
    return engine


def test_her_first_looks_at_what_she_keeps_leave_her_other_threads_running() -> None:
    engine = _engine()
    description, weights, position = described(CHESS), first_weights(CHESS).as_json(), placed(from_fen(MIDDLE))
    took, longest = _the_longest_wait_beside(
        lambda count: engine.seen_as_practice_sees(description, [position] * count, weights))
    assert took >= LONG_ENOUGH
    # Held, the other thread waits the whole reading; let go, it waits about its own sleep.
    assert longest < took / 4


def test_her_judgement_of_each_position_leaves_her_other_threads_running() -> None:
    engine = _engine()
    judgement = engine.Judgement(described(CHESS), first_weights(CHESS).as_json())
    position = placed(from_fen(MIDDLE))
    took, longest = _the_longest_wait_beside(lambda count: judgement.of_each([position] * count))
    assert took >= LONG_ENOUGH
    assert longest < took / 4
    # Not features_of_each: its reading is let go too, but what it hands back is 793 numbers a position, and making
    # them Python's takes longer than reading them and cannot be done without the lock.


def test_positions_read_together_are_judged_as_each_is_alone() -> None:
    engine = _engine()
    judgement = engine.Judgement(described(CHESS), first_weights(CHESS).as_json())
    positions = [placed(from_fen(MIDDLE)), placed(from_fen("7k/8/8/8/8/8/1r6/1R5K w - -"))]
    assert judgement.of_each(positions) == [judgement.of_each([p])[0] for p in positions]
    assert judgement.features_of_each(positions) == [judgement.features_of_each([p])[0] for p in positions]
