"""A periodic read that takes longer than its period says where the time went (core/runtime/foundations.py).

LIVE 28 November 2026 the 1 Hz rate group named telemetry_sample at 3073 ms. The group times the whole await: waiting
for a thread of the shared pool, the read itself, and waiting for the loop to take the answer, and it said none of
which.
"""
from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor

from core.runtime import foundations


def _a_read() -> None:
    time.sleep(0.05)
    foundations._note_longest_part("a_read", [("the slow part", 0.05), ("a quick part", 0.001)])


def test_a_read_kept_waiting_for_a_thread_says_so_and_names_its_longest_part(caplog):
    async def main():
        loop = asyncio.get_running_loop()
        pool = ThreadPoolExecutor(max_workers=1)
        loop.set_default_executor(pool)
        holding_the_only_thread = loop.run_in_executor(None, time.sleep, 0.15)
        await foundations._run_periodic_read_off_loop(_a_read, said_over_s=0.1)
        await holding_the_only_thread
        pool.shutdown(wait=True)

    with caplog.at_level(logging.INFO, logger=foundations.logger.name):
        asyncio.run(main())

    split = foundations._READ_SPLITS["a_read"]
    assert split["waiting_for_a_thread_s"] >= 0.1, split
    assert 0.04 <= split["reading_s"] < split["took_s"], split
    assert split["longest_part"] == "the slow part", split
    said = [r.getMessage() for r in caplog.records if r.getMessage().startswith("a_read took")]
    assert said and "waiting for a thread" in said[0] and "longest part the slow part" in said[0], said


def test_a_read_inside_its_period_says_nothing(caplog):
    foundations._READ_SPLITS.pop("a_read", None)
    with caplog.at_level(logging.INFO, logger=foundations.logger.name):
        asyncio.run(foundations._run_periodic_read_off_loop(_a_read, said_over_s=5.0))
    assert "a_read" not in foundations._READ_SPLITS
    assert not [r for r in caplog.records if r.getMessage().startswith("a_read took")]


def test_each_diagnostics_update_and_each_sampler_is_timed():
    from core.fsw.telemetry_samplers import (
        register_sampler,
        reset_samplers_for_test,
        run_registered_samplers,
    )
    from core.health.diagnostics_aggregator import DiagnosticsAggregator

    aggregator = DiagnosticsAggregator()
    aggregator.updater("a component")
    aggregator.update_all()
    assert [name for name, _ in aggregator.last_update_took()] == ["a component"]

    reset_samplers_for_test()
    try:
        register_sampler("slow", lambda: time.sleep(0.02), owner="tests")
        assert run_registered_samplers()["slow"]["took_s"] >= 0.02
    finally:
        reset_samplers_for_test()
