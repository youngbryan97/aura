"""A file lock still in use as a test is torn down is waited for, and one that is never let go is still a leak
(core/runtime/atomic_writer.py, tests/conftest.py)."""
import fcntl
import os
import threading
import time

import pytest

from core.runtime import atomic_writer
from core.runtime.atomic_writer import (
    a_file_lock_is_in_use,
    interprocess_file_lock,
    wait_for_file_locks,
)
from tests.conftest import (
    HermeticResourceSandbox,
    leaked_files_a_background_writer_owns,
    wait_out_declared_background_writers,
)


def _held_by_a_thread(path, let_go: threading.Event, held: threading.Event) -> threading.Thread:
    def hold() -> None:
        with interprocess_file_lock(path):
            held.set()
            let_go.wait(10)

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    assert held.wait(5)
    return thread


def test_one_held_by_a_thread_is_waited_for_until_it_is_let_go(tmp_path):
    let_go, held = threading.Event(), threading.Event()
    thread = _held_by_a_thread(tmp_path / "lane.lock", let_go, held)
    try:
        assert a_file_lock_is_in_use()
        threading.Timer(0.3, let_go.set).start()
        began = time.monotonic()
        assert "core.runtime.atomic_writer" in wait_out_declared_background_writers(5.0)
        assert 0.1 < time.monotonic() - began < 4.0 and not a_file_lock_is_in_use()
    finally:
        let_go.set()
        thread.join(5)
    assert "core.runtime.atomic_writer" not in wait_out_declared_background_writers(0.1)


def test_one_never_let_go_is_still_a_leak(tmp_path):
    lock, let_go, held = tmp_path / "lane.lock", threading.Event(), threading.Event()
    thread = _held_by_a_thread(lock, let_go, held)
    try:
        assert wait_for_file_locks(0.1) is False and a_file_lock_is_in_use()
        assert "core.runtime.atomic_writer" not in leaked_files_a_background_writer_owns({str(lock)})
    finally:
        let_go.set()
        thread.join(5)
    assert wait_for_file_locks(1.0)


def test_one_waiting_on_another_holder_is_in_use_and_one_that_fails_is_not(tmp_path, monkeypatch):
    lock, taken = tmp_path / "lane.lock", threading.Event()
    other = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(other, fcntl.LOCK_EX)

    def take() -> None:
        with interprocess_file_lock(lock):
            taken.set()

    thread = threading.Thread(target=take, daemon=True)
    thread.start()
    try:
        ends = time.monotonic() + 5
        while not a_file_lock_is_in_use() and time.monotonic() < ends:
            time.sleep(0.01)
        assert a_file_lock_is_in_use() and not taken.is_set()
    finally:
        os.close(other)
        thread.join(5)
    assert taken.is_set() and not a_file_lock_is_in_use()

    def fails(*_args):
        raise OSError("no locks here")

    monkeypatch.setattr(atomic_writer.fcntl, "flock", fails)
    with pytest.raises(OSError, match="no locks here"), interprocess_file_lock(tmp_path / "another.lock"):
        raise AssertionError("it was not taken")
    assert not a_file_lock_is_in_use()


def test_one_shut_at_any_look_was_in_use_and_one_open_at_all_of_them_was_left(tmp_path, monkeypatch):
    sandbox = HermeticResourceSandbox(root=tmp_path / "in-use")
    began, looks = time.monotonic(), []

    def taken_again_and_again():
        # Open at each look the harness took before, and let go each time it asked who held it.
        looks.append(time.monotonic() - began)
        shut = looks[-1] > 1.5 and len(looks) % 2
        return {"children": set(), "listeners": set(), "open_files": set() if shut else {str(tmp_path / "lane.lock")}}

    monkeypatch.setattr(sandbox, "leaks", taken_again_and_again)
    sandbox.close_and_assert_clean()

    sandbox = HermeticResourceSandbox(root=tmp_path / "left")
    with open(tmp_path / "left-open", "w") as left, pytest.raises(pytest.fail.Exception, match="left-open"):
        left.write("x")
        sandbox.close_and_assert_clean()
