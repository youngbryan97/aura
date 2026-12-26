"""A process began when it began, whatever is done to the clock afterwards.

25 December 2026: the Mac put its clock forward by 0.07 s, psutil moved every process's start by a whole second, and she took
her own running process for one that had ended and shut herself down.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import psutil
import pytest

from core.runtime.when_a_process_began import when_it_began

on_a_mac = pytest.mark.skipif(sys.platform != "darwin", reason="psutil moves the start it read from the kernel on macOS")


@pytest.fixture
def the_clock_was_put_forward(monkeypatch):
    """The machine's start reads a whole second later than it did when psutil was imported."""
    from psutil import _psosx

    if not hasattr(_psosx, "INIT_BOOT_TIME"):
        pytest.skip("this psutil never moved it")
    before = psutil.Process().create_time()
    monkeypatch.setattr(_psosx, "boot_time", lambda: _psosx.INIT_BOOT_TIME + 1.0)
    return before


@on_a_mac
def test_a_process_is_the_one_it_was_after_the_clock_is_put_right(the_clock_was_put_forward):
    assert psutil.Process().create_time() == the_clock_was_put_forward + 1.0, "what psutil says has moved"
    assert when_it_began(psutil.Process()) == the_clock_was_put_forward


@on_a_mac
def test_she_does_not_take_her_own_process_for_one_that_has_ended(monkeypatch, request):
    from core.runtime.model_lane_control import (
        ProcessLiveness,
        _default_process_liveness,
        process_identity_for_pid,
    )
    from core.runtime.resource_observation import HostResourceObserver

    machine = HostResourceObserver()
    held = process_identity_for_pid(os.getpid(), observer=machine)
    request.getfixturevalue("the_clock_was_put_forward")
    assert _default_process_liveness(held, observer=machine) is ProcessLiveness.ALIVE
    assert _default_process_liveness(type(held)(held.pid, held.started_at - 5.0), observer=machine) is ProcessLiveness.DEAD, (
        "a number used again is still another process")


def test_a_stand_in_and_an_older_psutil_are_read_too():
    assert when_it_began(SimpleNamespace(create_time=lambda: 12.5)) == 12.5

    class Older:
        def create_time(self):
            return 7.0

    assert when_it_began(SimpleNamespace(_proc=Older(), create_time=lambda: 7.0)) == 7.0
