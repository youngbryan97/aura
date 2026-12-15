"""Her trace hook reads the process inside logging, so nothing it meets may raise into the code that logged.

Q09, 13 November 2026: `test_orphan_reclaimed_before_memory_admission` passed alone and failed in a batch. Once an
earlier test had installed the trace hook, the worker spawn's own log line read the process through psutil, which the
test had stood in for with a process that has no memory_info, and AttributeError came out of the spawn.
"""
from __future__ import annotations

import asyncio
import logging
import os

from core.resilience import omni_tracer


class _AProcessWithoutMemory:
    pid = 999999


def test_a_stand_in_process_leaves_the_trace_its_pid(monkeypatch):
    monkeypatch.setattr(omni_tracer.psutil, "Process", lambda pid: _AProcessWithoutMemory())
    assert omni_tracer._get_system_context() == {"pid": os.getpid()}


def test_one_async_failure_keeps_its_default_log_and_one_failure_charge(monkeypatch, caplog):
    traces = []
    monkeypatch.setattr(omni_tracer, "write_trace", lambda source, *args, **kwargs: traces.append(source))
    logger = logging.getLogger("asyncio")
    handler = omni_tracer.OmniLogHandler()
    loop = asyncio.new_event_loop()
    logger.addHandler(handler)
    try:
        failure = RuntimeError("late reply")
        omni_tracer._asyncio_exception_handler(loop, {"message": "failed operation", "exception": failure})
        assert any(record.exc_info and record.exc_info[1] is failure for record in caplog.records)
        assert traces == ["asyncio_handler"]
        logger.error("separate operation", exc_info=failure)
        assert traces == ["asyncio_handler", "log_error"]
    finally:
        logger.removeHandler(handler)
        loop.close()
