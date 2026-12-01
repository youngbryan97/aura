"""Whatever reads her projects never waits while a change of one is kept on disk (core/agency/projects.py).

Some of what reads them is on her main loop, and one lock was held for both. LIVE 1 December 2026, minutes after her
projects could first be saved where she runs, lockdep reported a write under it. It was never seen to hold her up.
"""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from core.agency.projects import Lifecycle, ProjectLedger
from core.runtime import her_writes
from core.runtime.lockdep import SANCTIONED_BLOCKING_LOCKS, assert_no_locks_held, get_validator

pytestmark = pytest.mark.unit


@pytest.fixture
def ledger(tmp_path: Path) -> ProjectLedger:
    return ProjectLedger(tmp_path / "projects.jsonl")


def _proposed(ledger: ProjectLedger) -> str:
    return ledger.propose(origin_drive="a test", thesis="the shed is painted", acceptance_criteria=["it is green"]).project_id


class _SlowDisk:
    """A disk that keeps each line only once it is let, and what was held as each was written."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.began, self.let = threading.Event(), threading.Event()
        self.held: list[list[str]] = []
        self.offends: list[list[str]] = []
        self.kept: list[dict] = []
        monkeypatch.setattr(her_writes, "governed", self)

    def __call__(self, _how: str, path: Path, line: str, *, source: str) -> None:
        self.held.append(get_validator().held_names())
        self.offends.append(assert_no_locks_held("a write"))
        self.began.set()
        assert self.let.wait(10), "the disk was never let go on"
        with Path(path).open("a", encoding="utf-8") as kept:
            kept.write(line)
        self.kept.append(json.loads(line))


def test_every_way_of_reading_answers_while_a_change_is_kept(ledger: ProjectLedger, monkeypatch: pytest.MonkeyPatch) -> None:
    project_id = _proposed(ledger)
    disk = _SlowDisk(monkeypatch)
    with ThreadPoolExecutor(max_workers=4) as threads:
        change = threads.submit(ledger.transition, project_id, Lifecycle.ACTIVE)
        try:
            assert disk.began.wait(5)
            for read in (ledger.all, ledger.active, lambda: ledger.get(project_id)):
                assert threads.submit(read).result(timeout=2)
            assert not change.done(), "the change was still being kept as each was read"
        finally:
            disk.let.set()
        assert change.result(timeout=5).lifecycle is Lifecycle.ACTIVE
    assert ProjectLedger(ledger.path).get(project_id).lifecycle is Lifecycle.ACTIVE


def test_only_the_lock_that_readers_never_take_is_held_for_the_disk(ledger: ProjectLedger, monkeypatch: pytest.MonkeyPatch) -> None:
    project_id = _proposed(ledger)
    disk = _SlowDisk(monkeypatch)
    disk.let.set()
    ledger.transition(project_id, Lifecycle.ACTIVE)
    assert len(disk.held) == 1 and "agency.projects.writes" in disk.held[0] and "agency.projects" not in disk.held[0]
    assert disk.offends == [[]]
    # It says why it is held for one, and the one that readers take is held for none.
    assert SANCTIONED_BLOCKING_LOCKS["agency.projects.writes"] and "agency.projects" not in SANCTIONED_BLOCKING_LOCKS


def test_changes_are_kept_one_at_a_time_and_in_the_order_they_were_made(ledger: ProjectLedger, monkeypatch: pytest.MonkeyPatch) -> None:
    project_id = _proposed(ledger)
    disk = _SlowDisk(monkeypatch)
    with ThreadPoolExecutor(max_workers=2) as threads:
        first = threads.submit(ledger.attach_artifact, project_id, "one")
        try:
            assert disk.began.wait(5)
            second = threads.submit(ledger.attach_artifact, project_id, "two")
            # It waits for the first to be kept: it has not been made, so it is not in what is kept of the first.
            with pytest.raises(TimeoutError):
                second.result(timeout=0.3)
            assert len(disk.held) == 1
        finally:
            disk.let.set()
        first.result(timeout=5), second.result(timeout=5)
    assert [kept["snapshot"]["artifacts"] for kept in disk.kept] == [["one"], ["one", "two"]]
    assert ProjectLedger(ledger.path).get(project_id).artifacts == ["one", "two"]


def test_a_change_that_cannot_be_kept_is_put_back_and_the_next_one_is_made(ledger: ProjectLedger, monkeypatch: pytest.MonkeyPatch) -> None:
    project_id = _proposed(ledger)
    keep = her_writes.governed

    def full(*_how, **_why):
        raise OSError("the disk is full")

    monkeypatch.setattr(her_writes, "governed", full)
    with pytest.raises(OSError, match="the disk is full"):
        ledger.transition(project_id, Lifecycle.ACTIVE)
    assert ledger.get(project_id).lifecycle is Lifecycle.PROPOSED and ledger.active() == []

    monkeypatch.setattr(her_writes, "governed", keep)
    ledger.attach_artifact(project_id, "one")
    assert ledger.get(project_id).artifacts == ["one"] and ledger.get(project_id).lifecycle is Lifecycle.PROPOSED
    assert ProjectLedger(ledger.path).get(project_id).artifacts == ["one"]
