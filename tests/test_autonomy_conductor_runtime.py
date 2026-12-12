import asyncio
import json
import threading

import pytest

from core.runtime import autonomy_conductor as conductor_module
from core.runtime.autonomy_conductor import AutonomyConductor
from core.runtime.errors import get_degradation_tracker


def test_keeper_completion_waits_for_durable_work_off_loop(monkeypatch, tmp_path):
    from core.container import ServiceContainer

    async def scenario():
        loop = asyncio.get_running_loop()
        loop_thread = threading.get_ident()
        started = asyncio.Event()
        release = threading.Event()

        class Keeper:
            def keep(self):
                assert threading.get_ident() != loop_thread
                loop.call_soon_threadsafe(started.set)
                assert release.wait(5)
                return {"kept": True}

        monkeypatch.setattr(ServiceContainer, "get", lambda *a, **kw: Keeper())
        conductor = AutonomyConductor(tmp_path / "autonomy.jsonl")
        task = asyncio.create_task(conductor._job_remember_what_she_invented())
        try:
            await asyncio.wait_for(started.wait(), 2)
            assert not task.done()
        finally:
            release.set()
        assert await asyncio.wait_for(task, 2) == {"kept": True}

    asyncio.run(scenario())


@pytest.mark.parametrize("deferred", [False, True])
def test_ledger_write_yields_without_reporting_early_completion(monkeypatch, tmp_path, deferred):
    async def scenario():
        started = asyncio.Event()
        release = asyncio.Event()
        entries = []

        class SlowGateway:
            async def append_text_async(self, path, text, **kwargs):
                started.set()
                await release.wait()
                entries.append(json.loads(text))

            def append_text(self, *args, **kwargs):
                pytest.fail("synchronous ledger write on the event loop")

        monkeypatch.setattr(conductor_module, "get_file_write_gateway", SlowGateway)
        conductor = AutonomyConductor(tmp_path / "autonomy.jsonl")
        conductor.register("probe", 1, lambda: {"ok": True}, run_immediately=True)
        monkeypatch.setattr(conductor, "_job_policy_reason", lambda job: "busy" if deferred else "")
        task = asyncio.create_task(conductor.run_due_once())
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            assert not task.done()
            assert entries == []
            release.set()
            result = await asyncio.wait_for(task, timeout=2)
            expected = "deferred" if deferred else "ok"
            assert result["probe"]["last_status"] == expected
            assert entries[0]["job"]["last_status"] == expected
        finally:
            release.set()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


def test_failed_job_records_degradation_and_keeps_conductor_alive(tmp_path):
    async def scenario():
        tracker = get_degradation_tracker()
        tracker.reset()

        def failing_job():
            failing_job.calls += 1
            raise RuntimeError("job unavailable")

        failing_job.calls = 0
        conductor = AutonomyConductor(tmp_path / "autonomy.jsonl")
        conductor.register("repair_cycle", 1, failing_job, run_immediately=True)

        result = await conductor.run_due_once()

        assert failing_job.calls == 1
        assert result["repair_cycle"]["last_status"] == "failed"
        assert result["repair_cycle"]["failures"] == 1
        assert any(
            "kept conductor alive" in record.action
            for record in tracker.recent(subsystem="autonomy_conductor")
        )
        assert (tmp_path / "autonomy.jsonl").read_text(encoding="utf-8").strip()
        tracker.reset()

    asyncio.run(scenario())


def test_non_mapping_job_result_is_preserved_as_value(tmp_path):
    async def scenario():
        conductor = AutonomyConductor(tmp_path / "autonomy.jsonl")
        conductor.register("value_job", 1, lambda: ["alpha", "beta"], run_immediately=True)

        result = await conductor.run_due_once()
        ledger_entry = json.loads((tmp_path / "autonomy.jsonl").read_text(encoding="utf-8"))

        assert result["value_job"]["last_status"] == "ok"
        assert result["value_job"]["last_result"] == {"value": ["alpha", "beta"]}
        assert ledger_entry["job"]["last_result"] == {"value": ["alpha", "beta"]}

    asyncio.run(scenario())


def test_ledger_append_uses_internal_governance_in_strict_mode(monkeypatch, tmp_path):
    async def scenario():
        monkeypatch.setenv("AURA_GOVERNANCE_MODE", "strict")
        conductor = AutonomyConductor(tmp_path / "autonomy.jsonl")
        conductor.register("strict_job", 1, lambda: {"ok": True}, run_immediately=True)

        result = await conductor.run_due_once()
        ledger_entry = json.loads((tmp_path / "autonomy.jsonl").read_text(encoding="utf-8"))

        assert result["strict_job"]["last_status"] == "ok"
        assert ledger_entry["job"]["name"] == "strict_job"
        assert ledger_entry["job"]["last_result"] == {"ok": True}

    asyncio.run(scenario())


def test_ledger_append_failure_keeps_in_memory_job_status(tmp_path):
    async def scenario():
        tracker = get_degradation_tracker()
        tracker.reset()
        conductor = AutonomyConductor(tmp_path)
        conductor.register("ledger_down", 1, lambda: {"ok": True}, run_immediately=True)

        result = await conductor.run_due_once()

        assert result["ledger_down"]["last_status"] == "ok"
        assert result["ledger_down"]["last_result"] == {"ok": True}
        assert any(
            "ledger append failed" in record.action
            for record in tracker.recent(subsystem="autonomy_conductor")
        )
        tracker.reset()

    asyncio.run(scenario())


def test_start_fails_closed_when_task_ownership_fails(monkeypatch, tmp_path):
    async def scenario():
        tracker = get_degradation_tracker()
        tracker.reset()

        calls = 0

        def task_owner_unavailable(*_args, **_kwargs):
            nonlocal calls
            calls += 1
            raise RuntimeError("task ownership unavailable")

        monkeypatch.setattr(conductor_module, "create_tracked_task", task_owner_unavailable)
        conductor = AutonomyConductor(tmp_path / "autonomy.jsonl")
        conductor.register("idle", 60, lambda: {}, run_immediately=False)

        with pytest.raises(RuntimeError, match="task ownership unavailable"):
            await conductor.start()

        assert calls == 1
        assert conductor._task is None
        assert any(
            "failed closed" in record.action
            for record in tracker.recent(subsystem="autonomy_conductor")
        )
        tracker.reset()

    asyncio.run(scenario())


def test_register_rejects_invalid_job_contract(tmp_path):
    conductor = AutonomyConductor(tmp_path / "autonomy.jsonl")

    with pytest.raises(ValueError):
        conductor.register("", 1, lambda: {})
    with pytest.raises(ValueError):
        conductor.register("bad_interval", 0, lambda: {})
    with pytest.raises(TypeError):
        conductor.register("bad_callable", 1, None)


def test_non_immediate_job_becomes_due_after_its_first_interval(tmp_path):
    conductor = AutonomyConductor(tmp_path / "autonomy.jsonl")
    conductor.register("delayed", 60, lambda: {"ok": True}, run_immediately=False)

    job = conductor.jobs["delayed"]

    assert job.due(job.next_eligible_at - 0.001) is False
    assert job.due(job.next_eligible_at) is True


def test_default_conductor_schedules_bounded_internal_deliberation(tmp_path):
    conductor = AutonomyConductor(tmp_path / "autonomy.jsonl")

    conductor.register_defaults()

    job = conductor.jobs["internal_deliberation_cycle"]
    assert job.policy == "research"
    assert job.run_immediately is False
    assert job.interval_s == 30 * 60.0


def test_the_conductor_beats_while_a_long_job_of_its_sweep_runs(tmp_path, monkeypatch, caplog):
    """LIVE 2026-11-10: her goal pass, a job of the sweep, took three to four minutes. One heartbeat a sweep read as
    a dead conductor at 150 s; the watchdog restarted it three times and then sent the module to be rewritten."""
    import logging
    import time

    monkeypatch.setattr(conductor_module, "_A_SWEEP_EVERY_S", 0.02)

    async def scenario():
        conductor = AutonomyConductor(tmp_path / "autonomy.jsonl")
        beats = []
        monkeypatch.setattr(conductor, "_beat", lambda: beats.append(time.monotonic()))

        async def her_goal_pass():
            await asyncio.sleep(0.2)
            conductor._stop.set()
            return {"ok": True}

        conductor.register("her_goal_pass", 0.05, her_goal_pass, run_immediately=True)
        conductor._stop = asyncio.Event()
        await asyncio.wait_for(conductor._run(), timeout=5)
        return beats, conductor.jobs["her_goal_pass"].last_status

    with caplog.at_level(logging.WARNING, logger=conductor_module.logger.name):
        beats, status = asyncio.run(scenario())
    assert status == "ok", "the long job ran to its end"
    assert len(beats) >= 5, "a beat at the sweep's start, then one each 0.02 s of the job's 0.2 s"
    said = [r.getMessage() for r in caplog.records if "her_goal_pass" in r.getMessage()]
    assert len(said) == 1 and "past its interval" in said[0], "a job past its interval is said once, by name"


class _DriverGoneError(Exception):
    """An error of a type no tuple in the conductor names, as Playwright's Error is."""


def test_a_job_failing_with_an_error_of_any_type_is_that_job_s_failure(tmp_path):
    """LIVE 2026-12-12: a job's browser lost its driver, and Playwright's Error, which the conductor's tuple did not
    name, ended the sweep and the conductor with it."""
    async def scenario():
        tracker = get_degradation_tracker()
        tracker.reset()

        async def a_job_whose_browser_went():
            raise _DriverGoneError("Browser.close: Connection closed while reading from the driver")

        conductor = AutonomyConductor(tmp_path / "autonomy.jsonl")
        conductor.register("what_else_it_could_be", 1, a_job_whose_browser_went, run_immediately=True)
        result = await conductor.run_due_once()
        assert result["what_else_it_could_be"]["last_status"] == "failed"
        assert any("kept conductor alive" in r.action for r in tracker.recent(subsystem="autonomy_conductor"))
        tracker.reset()

    asyncio.run(scenario())


def test_a_conductor_that_ended_on_an_error_of_any_type_can_still_be_stopped(tmp_path):
    """Every restart of the conductor stopped it first, and the stop raised the error it had ended on, so for an hour
    and a half no restart got past the stop."""
    async def scenario():
        tracker = get_degradation_tracker()
        tracker.reset()
        conductor = AutonomyConductor(tmp_path / "autonomy.jsonl")
        conductor._stop = asyncio.Event()

        async def ended():
            raise _DriverGoneError("Browser.close: Connection closed while reading from the driver")

        conductor._task = asyncio.get_running_loop().create_task(ended())
        await asyncio.wait({conductor._task})
        await conductor.stop()
        assert any("completed conductor stop" in r.action for r in tracker.recent(subsystem="autonomy_conductor"))
        tracker.reset()

    asyncio.run(scenario())
