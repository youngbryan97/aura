"""A background warm must not hold the encoder through a foreground recall.

Live, 2026-09-20: "embedding one query took 37.5s (SharedEmbeddingLease);
1430 texts, 0 embedded now", inside an episodic recall that took 39.2s,
inside a CognitiveRoutingPhase that took 49.6s. That is the event-loop lag
that killed `state_vault` and `SensoryGate`, and RAM was at 37% — nothing
was short of memory. The query had every document cached and did no work at
all: it waited for the encode lock while a 1,430-text warm held it.

The yield between batches existed already and asked the wrong question. It
read `primary_inference_active()`, which is whether the model is GENERATING,
and a recall runs before generation starts. Somebody waiting for the lock is
the fact that matters, and it needs no notion of foreground.
"""
from __future__ import annotations

import threading
import time

import pytest

from core.memory.vector_memory_engine import EmbeddingEngine, EmbeddingWorkDeferredError, encoding_until


@pytest.fixture
def engine() -> EmbeddingEngine:
    return EmbeddingEngine.__new__(EmbeddingEngine)


def _bare(engine: EmbeddingEngine) -> EmbeddingEngine:
    """Only the two locks and the counter: no model, no checkout, no threads."""
    from core.runtime.lockdep import LockRank, checked_lock

    engine._encode_lock = checked_lock("test.encode", rank=LockRank.LEAF)
    engine._encode_queue_lock = checked_lock("test.encode_queue", rank=LockRank.LEAF)
    engine._encode_queue = 0
    return engine


def test_a_waiter_makes_a_background_batch_defer(engine: EmbeddingEngine, monkeypatch) -> None:
    subject = _bare(engine)
    monkeypatch.setattr(
        EmbeddingEngine, "_primary_inference_active", staticmethod(lambda: False)
    )

    assert subject._background_should_defer() is False

    holding = threading.Event()
    release = threading.Event()
    saw = {}

    def _warm() -> None:
        with subject._encoding():
            holding.set()
            release.wait(5.0)
            saw["while_waited_on"] = subject._background_should_defer()

    warm = threading.Thread(target=_warm)
    warm.start()
    assert holding.wait(5.0)
    assert subject._background_should_defer() is False, "nobody is waiting yet"

    recall = threading.Thread(target=lambda: subject._encoding().__enter__())
    recall.start()
    deadline = time.monotonic() + 5.0
    while subject._encode_queue < 2 and time.monotonic() < deadline:
        time.sleep(0.01)

    assert subject._encode_queue == 2
    release.set()
    warm.join(5.0)
    recall.join(5.0)

    assert saw["while_waited_on"] is True


def test_generation_still_makes_it_defer(engine: EmbeddingEngine, monkeypatch) -> None:
    """The reason that was already there has to keep working."""
    subject = _bare(engine)
    monkeypatch.setattr(
        EmbeddingEngine, "_primary_inference_active", staticmethod(lambda: True)
    )

    assert subject._background_should_defer() is True


def test_a_lone_holder_does_not_defer_to_itself(engine: EmbeddingEngine, monkeypatch) -> None:
    """The holder is in the queue, so the test is two, not one."""
    subject = _bare(engine)
    monkeypatch.setattr(
        EmbeddingEngine, "_primary_inference_active", staticmethod(lambda: False)
    )

    with subject._encoding():
        assert subject._encode_queue == 1
        assert subject._background_should_defer() is False

    assert subject._encode_queue == 0


def test_a_raised_body_does_not_leak_a_queue_slot(engine: EmbeddingEngine) -> None:
    subject = _bare(engine)

    with pytest.raises(EmbeddingWorkDeferredError):
        with subject._encoding():
            raise EmbeddingWorkDeferredError("boom")

    assert subject._encode_queue == 0


def test_expired_optional_work_leaves_the_encoder_queue(engine: EmbeddingEngine) -> None:
    subject = _bare(engine)
    deferred = threading.Event()

    def read() -> None:
        try:
            with encoding_until(time.monotonic() + 0.1), subject._encoding():
                pass
        except EmbeddingWorkDeferredError:
            deferred.set()

    with subject._encoding():
        contender = threading.Thread(target=read)
        contender.start()
        assert deferred.wait(2)
        assert subject._encode_queue == 1
    contender.join(2)
    assert subject._encode_queue == 0


def _splats_naming_the_encoder() -> list[dict]:
    from core.runtime.lockdep import lockdep_report

    return [
        splat
        for splat in lockdep_report()["splats"]
        if any("test.encode" in name for name in (*splat["held"], splat["acquiring"]))
    ]


def test_the_two_locks_are_never_nested(engine: EmbeddingEngine, monkeypatch) -> None:
    """Both are LEAF, and lockdep requires strictly increasing rank.

    Counting only the WAITERS meant decrementing after acquiring the encode
    lock, which nests one LEAF inside another. The first live boot after
    that change recorded a rank_inversion splat naming both lines. Here a
    warm holds the encoder while a recall queues behind it, under lockdep.
    """
    from core.runtime.lockdep import reset_lockdep_for_test

    reset_lockdep_for_test()
    subject = _bare(engine)
    monkeypatch.setattr(
        EmbeddingEngine, "_primary_inference_active", staticmethod(lambda: False)
    )
    holding = threading.Event()
    release = threading.Event()

    def _warm() -> None:
        with subject._encoding():
            holding.set()
            release.wait(5.0)

    def _recall() -> None:
        with subject._encoding():
            pass

    warm = threading.Thread(target=_warm)
    warm.start()
    assert holding.wait(5.0)
    recall = threading.Thread(target=_recall)
    recall.start()
    deadline = time.monotonic() + 5.0
    while subject._encode_queue < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    release.set()
    warm.join(5.0)
    recall.join(5.0)

    assert subject._encode_queue == 0
    assert _splats_naming_the_encoder() == [], "the queue lock is taken inside the encode lock again"


def test_asking_whether_to_yield_takes_no_lock_inside_the_encode_lock(
    engine: EmbeddingEngine, monkeypatch
) -> None:
    """LIVE 2026-09-20, first boot after the encoder change: lockdep named a
    rank inversion — `encode_queue` (LEAF) acquired while holding `encode`
    (LEAF) — and tainted the runtime. The question is asked from inside the
    encode lock, so it reads the count and takes nothing."""
    from core.runtime.lockdep import reset_lockdep_for_test

    reset_lockdep_for_test()
    subject = _bare(engine)
    monkeypatch.setattr(
        EmbeddingEngine, "_primary_inference_active", staticmethod(lambda: False)
    )
    with subject._encoding():
        assert subject._background_should_defer() is False
        subject._encode_queue += 1  # somebody else now waiting
        assert subject._background_should_defer() is True
        subject._encode_queue -= 1

    assert _splats_naming_the_encoder() == []
