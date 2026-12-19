"""A fault from her own running is kept as the call it was raised in, and made again as a test that fails the same way.

Master Todo F15, 14 November 2026: her degradation records kept three frames of traceback and nothing a fault could be
reproduced from, and her fault-to-patch pipeline had no caller. A planted module in a tree of its own stands in for
her source here, so a real call raises, is kept, is written as a test and run in a real pytest process.
"""
from __future__ import annotations

import ast
import asyncio
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from core.runtime import a_call_that_failed
from core.runtime.a_call_that_failed import FailedCall, the_call_that_failed
from core.self_modification import faults_she_can_reproduce as faults

pytestmark = pytest.mark.unit

_PLANTED = textwrap.dedent('''
    import asyncio
    import sqlite3


    def share(total, parts, *, rounding=2):
        return round(total / parts, rounding)


    async def share_later(total, parts, *, rounding=2):
        await asyncio.sleep(0)
        return round(total / parts, rounding)


    def share_in_stages(total, parts):
        yield total
        yield round(total / parts)


    async def share_in_async_stages(total, parts):
        yield total
        await asyncio.sleep(0)
        yield round(total / parts)


    def save_record():
        cause = sqlite3.OperationalError("storage refused the write")
        cause.sqlite_errorcode = 19
        raise RuntimeError("could not write") from cause


    def nested():
        def inner(x):
            return 1 / x
        return inner(0)


    class Ledger:
        def __init__(self):
            self.rows = []

        def last(self):
            return self.rows[-1]

        @staticmethod
        def ratio(a, b):
            return a / b

        @classmethod
        def opened(cls, name):
            return {"name": name}[name]


    def takes_anything(thing):
        raise TypeError("no")


    def waits(seconds):
        raise TimeoutError(f"no answer in {seconds} s")


    class Holder:
        def __init__(self):
            self.thing = object()
            self.count = 3

        def use(self):
            return self.thing.missing
''')


@pytest.fixture
def planted(tmp_path, monkeypatch):
    package = tmp_path / "planted_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "planted.py").write_text(_PLANTED)
    monkeypatch.setattr(a_call_that_failed, "_ROOT", tmp_path.resolve())
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop("planted_pkg.planted", None)
    sys.modules.pop("planted_pkg", None)
    import planted_pkg.planted as module

    monkeypatch.setattr(faults, "where_heard_faults_are_kept", lambda: tmp_path / "state" / "heard.json")
    faults.forget_for_test()
    yield module
    faults.forget_for_test()


def _raised(call):
    try:
        call()
    except Exception as exc:  # noqa: BLE001 - the planted faults are what is being caught
        return exc
    raise AssertionError("the planted call did not raise")


def test_a_function_and_its_plain_arguments_are_kept(planted):
    kept = the_call_that_failed(_raised(lambda: planted.share(10, 0, rounding=3)))
    assert isinstance(kept, FailedCall)
    assert (kept.module, kept.qualname, kept.file) == ("planted_pkg.planted", "share", "planted_pkg/planted.py")
    assert kept.error_type == "builtins.ZeroDivisionError"
    assert kept.call_source("share") == "share(total=10, parts=0, rounding=3)"


def test_a_fault_check_timeout_keeps_no_unsettled_witness_or_scratch_logs(tmp_path, monkeypatch):
    from core.runtime import subprocess_gateway

    scratch = []

    class Gateway:
        def run(self, argv, *, env, timeout, **_options):
            log_dir = Path(env["AURA_LOG_DIR"])
            receipt = Path(env["AURA_FAULT_WITNESS"])
            assert log_dir.parent == receipt.parent
            log_dir.mkdir()
            (log_dir / "run.log").write_text("a timed out test")
            scratch.append(log_dir.parent)
            raise subprocess.TimeoutExpired(argv, timeout)

    monkeypatch.setattr(subprocess_gateway, "get_subprocess_gateway", Gateway)
    run = faults._run_the_test("tests/test_example.py", tmp_path)
    assert not run.failed and not run.witness and not run.observed
    assert "could not be run: TimeoutExpired" in run.output
    assert len(scratch) == 1 and not scratch[0].exists()


def test_the_fault_runner_distinguishes_setup_failure_from_a_test_that_runs(tmp_path):
    test = tmp_path / "test_witness.py"
    test.write_text("import pytest\n@pytest.fixture\ndef broken():\n    raise ValueError('setup')\n"
                    "def test_one(broken):\n    raise AssertionError('body')\n", encoding="utf-8")
    blocked = faults._run_the_test(test.name, tmp_path)
    assert blocked.failed and not blocked.observed and not blocked.witness
    test.write_text("def test_one():\n    pass\n", encoding="utf-8")
    observed = faults._run_the_test(test.name, tmp_path)
    assert not observed.failed and observed.observed


def test_slowly_progressing_fault_witness_has_a_wall_deadline(tmp_path, monkeypatch):
    import time
    from itertools import count

    from core.runtime import subprocess_gateway

    test = tmp_path / "test_slow_witness.py"
    test.write_text("import time\ndef test_wedge():\n    while True:\n        time.sleep(0.01)\n", encoding="utf-8")
    monkeypatch.setattr(faults, "_RUN_SECONDS", 1.0)
    # CPU measurements keep increasing below the CPU budget, even if the
    # host's process meter is unavailable in this test environment.
    progress = count(step=0.001)
    monkeypatch.setattr(subprocess_gateway, "_child_cpu_seconds", lambda _pid: next(progress))
    start = time.monotonic()
    run = faults._run_the_test(test.name, tmp_path)
    assert time.monotonic() - start < 10.0
    assert not run.observed and not run.failed and not run.witness
    assert "wall-time budget exhausted" in run.output


@pytest.mark.parametrize("replacement", ["cause.sqlite_errorcode = 20", "cause = ValueError('different cause')"])
def test_same_outer_exception_at_the_same_function_needs_the_same_cause(planted, tmp_path, replacement):
    kept = the_call_that_failed(_raised(planted.save_record))
    assert isinstance(kept, FailedCall)
    fault = faults.HeardFault(kept, "planted", 0.0, 0.0)
    assert asyncio.run(faults.reproduce(fault, tmp_path)).reproduced

    source = Path(planted.__file__)
    source.write_text(_PLANTED.replace("cause.sqlite_errorcode = 19", replacement) + "\n", encoding="utf-8")
    replayed = asyncio.run(faults.reproduce(fault, tmp_path))
    assert not replayed.reproduced
    assert "RuntimeError: could not write" in replayed.output


@pytest.mark.parametrize("call, why", [
    (lambda m: m.Holder().use(), "reads self.thing, a object, not a plain value"),
    (lambda m: m.nested(), "is defined inside another function"),
    (lambda m: m.takes_anything(object()), "is a object, not a plain value"),
])
def test_a_call_that_cannot_be_made_again_says_why(planted, call, why):
    kept = the_call_that_failed(_raised(lambda: call(planted)))
    assert isinstance(kept, str) and why in kept


def test_a_static_and_a_class_method_are_made_again_through_their_class(planted):
    ratio = the_call_that_failed(_raised(lambda: planted.Ledger.ratio(1, 0)))
    opened = the_call_that_failed(_raised(lambda: planted.Ledger.opened("box")))
    assert ratio.call_source("Ledger.ratio") == "Ledger.ratio(a=1, b=0)"
    assert opened.qualname == "Ledger.opened" and opened.call_source("Ledger.opened") == "Ledger.opened(name='box')"


def test_a_fault_raised_outside_her_source_is_not_kept(planted):
    assert the_call_that_failed(_raised(lambda: int("x"))) == "raised outside her source"


def test_an_argument_too_long_to_write_back_is_not_walked_whole(planted):
    kept = the_call_that_failed(_raised(lambda: planted.share("x" * 10_000_000, 0)))
    assert isinstance(kept, str) and "not a plain value" in kept


def test_every_degradation_record_carries_its_call(planted):
    from core.runtime.errors import record_degradation

    record = record_degradation("planted", _raised(lambda: planted.share(3, 0)), severity="debug",
                                action="kept the call", enforce_failure_policy=False)
    assert isinstance(record.failed_call, FailedCall) and record.failed_call.qualname == "share"


def test_each_fault_is_heard_once_however_often_it_recurs(planted):
    from core.runtime.errors import DegradationRecord

    def record_of(exc, at):
        return DegradationRecord("planted", "warning", type(exc).__name__, str(exc), "", at,
                                 failed_call=the_call_that_failed(exc))

    faults.hear(record_of(_raised(lambda: planted.share(1, 0)), 1.0))
    faults.hear(record_of(_raised(lambda: planted.share(2, 0)), 2.0))
    faults.hear(record_of(_raised(lambda: planted.Holder().use()), 3.0))     # cannot be made again: not kept
    (heard,) = faults.faults_heard()
    assert heard.call.qualname == "share" and heard.times == 2 and heard.last_at == 2.0


def test_the_test_written_for_a_fault_makes_the_same_call(planted):
    heard = faults.HeardFault(the_call_that_failed(_raised(lambda: planted.share(10, 0))), "planted", 0.0, 0.0)
    source = faults.test_source(heard)
    ast.parse(source)
    assert "from planted_pkg.planted import share" in source
    assert "_complete_call(share(total=10, parts=0, rounding=2), share)" in source


@pytest.mark.parametrize("async_call", [False, True])
def test_a_fault_is_reproduced_when_its_test_raises_what_she_raised(planted, tmp_path, async_call):
    """Run for real: the written test in a pytest process of its own, in the tree that holds the planted module."""
    capture = (lambda: asyncio.run(planted.share_later(10, 0))) if async_call else (lambda: planted.share(10, 0))
    heard = faults.HeardFault(the_call_that_failed(_raised(capture)), "planted", 0.0, 0.0)
    reproduced = asyncio.run(faults.reproduce(heard, tmp_path))
    assert reproduced.reproduced, reproduced.output
    defect = faults.as_defect(reproduced)
    assert defect.tests == (reproduced.test,) and defect.files == ("planted_pkg/planted.py",)

    # Mended, the same test passes, and it is no longer a defect.
    (tmp_path / "planted_pkg" / "planted.py").write_text(_PLANTED.replace("total / parts", "total / (parts or 1)"))
    mended = asyncio.run(faults.reproduce(heard, tmp_path))
    assert not mended.reproduced
    with pytest.raises(ValueError):
        faults.as_defect(mended)


@pytest.mark.parametrize("iteration", ["sync", "async"])
def test_iteration_replays_a_failure_after_the_first_yield(planted, tmp_path, iteration):
    async def observe_async():
        return [part async for part in planted.share_in_async_stages(10, 0)]

    def observe():
        if iteration == "async":
            return asyncio.run(observe_async())
        return list(planted.share_in_stages(10, 0))

    call = the_call_that_failed(_raised(observe))
    assert isinstance(call, FailedCall) and call.iteration == iteration
    fault = faults.HeardFault(call, "planted", 0.0, 0.0)
    replay = asyncio.run(faults.reproduce(fault, tmp_path))
    assert replay.observed and replay.reproduced

    Path(planted.__file__).write_text(_PLANTED.replace("total / parts", "total / (parts or 1)"), encoding="utf-8")
    repaired = asyncio.run(faults.reproduce(fault, tmp_path))
    assert repaired.observed and not repaired.reproduced


def test_why_a_fault_cannot_be_made_again_is_said_once(planted, caplog):
    import logging

    from core.runtime.errors import DegradationRecord

    exc = _raised(lambda: planted.Holder().use())
    record = DegradationRecord("planted", "warning", "AttributeError", "", "", 1.0,
                               failed_call=the_call_that_failed(exc))
    with caplog.at_level(logging.INFO, logger="Aura.SelfModification.Faults"):
        faults.hear(record)
        faults.hear(record)
    said = [r.getMessage() for r in caplog.records if "Not a fault she can make again" in r.getMessage()]
    assert len(said) == 1 and "reads self.thing" in said[0]


def _caught(error):
    try:
        raise error
    except BaseException as exc:  # noqa: BLE001 - a cancellation is a BaseException, and is what is being caught
        return exc


@pytest.mark.parametrize("error, why", [
    (subprocess.TimeoutExpired(["git", "-c", "core.fsmonitor=false", "status"], 1.0), "ran past a deadline"),
    (asyncio.CancelledError(), "cancelled by what waited on it"),
])
def test_a_deadline_or_a_cancellation_is_not_a_call_to_make_again(planted, error, why):
    assert why in the_call_that_failed(_caught(error))


def test_a_timeout_raised_in_her_own_function_is_not_kept(planted):
    """The frame is hers and its argument is plain, and still the call says nothing of why it ran out of time."""
    assert "ran past a deadline" in the_call_that_failed(_raised(lambda: planted.waits(5)))


def test_an_exception_recorded_without_being_raised_says_so(planted):
    """LIVE 16 November 2026: her turn outcome builds a TurnOutcomeError and records it, and it was said to have been
    raised outside her source."""
    assert "recorded without being raised" in the_call_that_failed(ValueError("made, then recorded"))


def test_a_fault_heard_before_a_restart_is_heard_after_it(planted):
    from core.runtime.errors import DegradationRecord

    exc = _raised(lambda: planted.share(10, 0, rounding=3))
    record = DegradationRecord("planted", "warning", "ZeroDivisionError", str(exc), "", 1.0,
                               failed_call=the_call_that_failed(exc))
    faults.hear(record)
    faults.hear(record)
    assert asyncio.run(faults.keep_what_was_heard())
    assert not asyncio.run(faults.keep_what_was_heard()), "nothing new was heard, so nothing is written"
    before = faults.faults_heard()

    faults.forget_for_test()              # what a new process starts with
    assert faults.faults_heard() == []
    assert faults.recall() == 1
    assert faults.faults_heard() == before
    (fault,) = before
    assert fault.times == 2 and fault.call.call_source("share") == "share(total=10, parts=0, rounding=3)"


@pytest.mark.asyncio
async def test_cancelling_the_first_waiter_does_not_let_an_older_fault_snapshot_win(planted, monkeypatch):
    import json
    from threading import Event

    from core.runtime.errors import DegradationRecord
    from core.runtime.file_write_gateway import get_file_write_gateway

    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = Event()
    published = []
    gateway = get_file_write_gateway()
    original_write = gateway.write_text

    def publish(path, payload, **kwargs):
        fingerprint_count = len(json.loads(payload))
        if fingerprint_count == 1:
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(5)
        original_write(path, payload, **kwargs)
        published.append(fingerprint_count)

    monkeypatch.setattr(gateway, "write_text", publish)
    first = _raised(lambda: planted.share(10, 0))
    faults.hear(DegradationRecord("planted", "warning", "ZeroDivisionError", str(first), "", 1.0,
                                  failed_call=the_call_that_failed(first)))
    initial = asyncio.create_task(faults.keep_what_was_heard())
    try:
        await asyncio.wait_for(entered.wait(), 5)
        initial.cancel()
        with pytest.raises(asyncio.CancelledError):
            await initial
        second = _raised(planted.Ledger().last)
        faults.hear(DegradationRecord("planted", "warning", "IndexError", str(second), "", 2.0,
                                      failed_call=the_call_that_failed(second)))
        latest = asyncio.create_task(faults.keep_what_was_heard())
        await asyncio.sleep(0)
        assert not latest.done()
        assert published == []
    finally:
        release.set()

    assert await asyncio.wait_for(latest, 5)
    assert published == [1, 2]
    faults.forget_for_test()
    assert faults.recall() == 2
    assert not await faults.keep_what_was_heard()


def test_reading_old_faults_cannot_acknowledge_an_unwritten_observation(planted):
    from core.runtime.errors import DegradationRecord

    exc = _raised(lambda: planted.share(10, 0))
    faults.hear(DegradationRecord("planted", "warning", "ZeroDivisionError", str(exc), "", 1.0,
                                  failed_call=the_call_that_failed(exc)))
    assert faults.recall() == 0
    assert asyncio.run(faults.keep_what_was_heard())
    faults.forget_for_test()
    assert faults.recall() == 1


def test_a_kept_file_that_cannot_be_read_loses_the_faults_and_says_so(planted, caplog):
    import logging

    path = faults.where_heard_faults_are_kept()
    path.parent.mkdir(parents=True)
    path.write_text("{not json")
    with caplog.at_level(logging.WARNING):
        assert faults.recall() == 0
    assert any("faults heard before this run are not mended" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("severity", ["debug", "info"])
def test_a_record_its_recorder_marked_expected_is_not_heard(planted, severity):
    """LIVE 16 November 2026 her reaper's NoSuchProcess, recorded at debug, was heard as a fault every boot."""
    from core.runtime.errors import DegradationRecord

    exc = _raised(lambda: planted.share(1, 0))
    faults.hear(DegradationRecord("planted", severity, "ZeroDivisionError", str(exc), "", 1.0,
                                  failed_call=the_call_that_failed(exc)))
    assert faults.faults_heard() == []


def test_a_fault_recorded_before_she_began_listening_is_heard(planted, monkeypatch):
    """LIVE 16 November 2026: a drill's planted fault was raised as her repair monitor started, before her autonomy
    module began listening, and was never heard."""
    from core.runtime.errors import DegradationRecord, DegradationTracker

    tracker = DegradationTracker()
    monkeypatch.setattr(faults, "get_degradation_tracker", lambda: tracker)
    monkeypatch.setattr(faults, "_LISTENING", [False])
    exc = _raised(lambda: planted.share(4, 0))
    tracker.record(DegradationRecord("planted", "warning", "ZeroDivisionError", str(exc), "", 1.0,
                                     failed_call=the_call_that_failed(exc)))
    assert faults.faults_heard() == []
    assert faults.listen() is True
    (heard,) = faults.faults_heard()
    assert heard.call.qualname == "share"


def test_a_method_is_kept_with_its_instance_written_back(planted):
    """Test carving: the instance a method raised on is rebuilt from its state, without its __init__."""
    ledger = planted.Ledger()
    ledger.rows = []
    kept = the_call_that_failed(_raised(ledger.last))
    assert isinstance(kept, FailedCall) and kept.qualname == "Ledger.last"
    assert (kept.receiver_module, kept.receiver_class, kept.receiver_state) == (
        "planted_pkg.planted", "Ledger", (("rows", "[]"),))
    source = faults.test_source(faults.HeardFault(kept, "planted", 0.0, 0.0))
    ast.parse(source)
    assert "receiver = Ledger.__new__(Ledger)" in source and "receiver.last()" in source


def test_an_attribute_a_method_never_names_is_left_out_of_its_instance(planted):
    holder = planted.Holder()
    holder.thing = None                  # plain now, and still named: kept
    kept = the_call_that_failed(_raised(holder.use))
    assert dict(kept.receiver_state) == {"thing": "None", "count": "3"}


def test_a_method_fault_is_reproduced_on_its_rebuilt_instance(planted, tmp_path):
    """Run for real: the written test rebuilds the ledger with no rows and calls last() on it."""
    heard = faults.HeardFault(the_call_that_failed(_raised(planted.Ledger().last)), "planted", 0.0, 0.0)
    reproduced = asyncio.run(faults.reproduce(heard, tmp_path))
    assert reproduced.reproduced, reproduced.output


def test_a_kept_method_fault_survives_a_restart(planted):
    from core.runtime.errors import DegradationRecord

    exc = _raised(planted.Ledger().last)
    faults.hear(DegradationRecord("planted", "warning", "IndexError", str(exc), "", 1.0,
                                  failed_call=the_call_that_failed(exc)))
    assert asyncio.run(faults.keep_what_was_heard())
    before = faults.faults_heard()
    faults.forget_for_test()
    assert faults.recall() == 1 and faults.faults_heard() == before


def test_the_same_fault_heard_again_gives_the_same_test(planted):
    """LIVE 27 November 2026 her fault's test was written again at each hearing with its count changed, and her workspace,
    a commit of hers on it and that change under it, could not be brought up to her source."""
    import dataclasses

    once = faults.HeardFault(the_call_that_failed(_raised(lambda: planted.share(10, 0))), "planted", 1.0, 1.0)
    again = dataclasses.replace(once, times=4, last_at=9.0)
    assert faults.test_source(once) == faults.test_source(again)


def test_a_matching_exception_from_a_different_call_does_not_confirm_the_fault(planted, tmp_path):
    original = the_call_that_failed(_raised(lambda: planted.share(10, 0)))
    from dataclasses import replace

    actual = tmp_path / "planted_pkg" / "planted.py"
    contents = actual.read_text(encoding="utf-8")
    replacement = contents.replace("total / parts", "_other(total, parts)")
    assert replacement != contents
    actual.write_text(replacement + "\n\ndef _other(total, parts):\n    return total / parts\n", encoding="utf-8")
    heard = faults.HeardFault(replace(original, error_message="division by zero"), "planted", 0.0, 0.0)

    result = asyncio.run(faults.reproduce(heard, tmp_path))

    assert "ZeroDivisionError" in result.output
    assert not result.reproduced
    assert result.raised_line is None
