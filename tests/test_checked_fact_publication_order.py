"""A later observation survives a slow reader and an inverted save order."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from core.epistemics import what_she_has_verified as facts
from core.runtime import atomic_writer, lockdep

pytestmark = pytest.mark.unit

CLAIM = "The South Gate opened in 1986."
FIRST = "https://www.britannica.com/topic/South-Gate"
SECOND = "https://archives.gov/gates"


def _observe(store, page):
    return store.attest(CLAIM, page, facts.SUPPORTED, CLAIM, source_digest=facts.source_text_digest(page))


def test_a_delayed_save_cannot_undo_independent_confirmation(tmp_path, monkeypatch):
    path = tmp_path / "facts.json"
    store = facts.VerifiedFacts(path)
    paused, release = Event(), Event()
    write = atomic_writer.atomic_write_text_behind

    def reverse_arrival(target, text, **kwargs):
        if target == path and not paused.is_set():
            paused.set()
            assert release.wait(10)
        return write(target, text, **kwargs)

    monkeypatch.setattr(atomic_writer, "atomic_write_text_behind", reverse_arrival)
    with ThreadPoolExecutor(max_workers=1) as pool:
        earlier = pool.submit(_observe, store, FIRST)
        try:
            assert paused.wait(10)
            assert _observe(store, SECOND).status == facts.VERIFIED
            assert facts.VerifiedFacts(path).get(CLAIM).status == facts.VERIFIED
        finally:
            release.set()
        earlier.result(timeout=10)

    reopened = facts.VerifiedFacts(path).get(CLAIM)
    assert reopened.status == facts.VERIFIED
    assert {row.url for row in reopened.attestations} == {FIRST, SECOND}


def test_simultaneous_first_readers_share_one_store(tmp_path, monkeypatch):
    path = tmp_path / "facts.json"
    paused, release = Event(), Event()
    open_store = facts.VerifiedFacts

    def open_slowly():
        local = open_store(path)
        if not paused.is_set():
            paused.set()
            assert release.wait(10)
        return local

    monkeypatch.setattr(facts, "_STORE", None)
    monkeypatch.setattr(facts, "VerifiedFacts", open_slowly)
    with ThreadPoolExecutor(max_workers=1) as pool:
        opening = pool.submit(facts.her_verified_facts)
        try:
            assert paused.wait(10)
            second = facts.her_verified_facts()
            _observe(second, SECOND)
        finally:
            release.set()
        first = opening.result(timeout=10)
    assert first is second is facts.her_verified_facts()
    assert _observe(first, FIRST).status == facts.VERIFIED
    assert open_store(path).get(CLAIM).status == facts.VERIFIED


def test_snapshot_assessment_runs_outside_the_fact_lock(tmp_path, monkeypatch):
    store = facts.VerifiedFacts(tmp_path / "facts.json")
    assess = facts._assess
    held = []

    def observe(readings):
        held.append(lockdep.get_validator().held_names())
        return assess(readings)

    monkeypatch.setattr(facts, "_assess", observe)
    _observe(store, FIRST)
    assert held and all("what_she_has_verified.facts" not in locks for locks in held)


def test_a_burst_on_the_loop_needs_one_snapshot_at_write_time(tmp_path, monkeypatch):
    from core.runtime import executors

    path = tmp_path / "deferred.json"
    store = facts.VerifiedFacts(path)
    pending, snapshots = [], []
    snapshot = store._as_text

    def count_snapshot():
        snapshots.append(1)
        return snapshot()

    def defer(run, *args, **kwargs):
        pending.append((run, args))

    monkeypatch.setattr(store, "_as_text", count_snapshot)
    monkeypatch.setattr(executors, "submit_blocking_io", defer)

    async def observe_both():
        _observe(store, FIRST)
        _observe(store, SECOND)

    asyncio.run(observe_both())
    try:
        assert not path.exists() and not snapshots
        assert len(pending) == 1
    finally:
        for run, args in pending:
            run(*args)
    assert len(snapshots) == 1
    assert facts.VerifiedFacts(path).get(CLAIM).status == facts.VERIFIED
