"""Interrupting work so that starting it again is not starting over.

LangGraph makes interrupt and resume first class. Aura had both halves apart —
a turn can be cancelled and a state can be checkpointed — and not the thing
that makes an interrupt useful: a record of WHERE the work stopped.

An interrupt without that is a cancellation. The work is gone and the next
attempt repeats it, which is why a long task interrupted near the end costs
the same as one interrupted at the start.
"""
from __future__ import annotations

import pytest

from core.state.a_checkpoint_and_its_writes import TheChannels
from core.state.stopping_and_starting_again import (
    WhyItStopped,
    forget_everything,
    interrupt,
    resume,
    what_was_interrupted,
)


@pytest.fixture(autouse=True)
def _clean():
    forget_everything()
    yield
    forget_everything()


# -------------------------------------------------------------- the record


def test_an_interruption_says_where_it_stopped_and_why():
    one = interrupt(
        "a long task",
        WhyItStopped.OUT_OF_TIME,
        checkpoint="after two steps",
        was_about_to="step three",
    )
    assert one.checkpoint == "after two steps"
    assert one.was_about_to == "step three"
    assert one.why is WhyItStopped.OUT_OF_TIME


def test_resuming_hands_back_what_it_was_about_to_do():
    """So the next attempt does not work it out again."""
    interrupt("a task", WhyItStopped.OUT_OF_TIME, was_about_to="step three")
    next_step, from_where = resume("a task")
    assert next_step == "step three"
    assert from_where.why is WhyItStopped.OUT_OF_TIME


def test_resuming_restores_the_checkpoint():
    channels = TheChannels()
    channels.write("plan", ["a", "b"], by="planner")
    channels.commit()
    channels.checkpoint("after two steps")
    channels.write("plan", ["a", "b", "c"], by="planner")
    channels.commit()

    interrupt("a task", WhyItStopped.OUT_OF_TIME, checkpoint="after two steps")
    resume("a task", channels=channels)
    assert channels.value("plan") == ["a", "b"]


def test_resuming_something_that_was_never_interrupted_is_nothing():
    assert resume("never stopped") == (None, None)


def test_interrupting_twice_keeps_where_it_is_now():
    """Keeping the first would resume into the past."""
    interrupt("a task", WhyItStopped.OUT_OF_TIME, was_about_to="step two")
    interrupt("a task", WhyItStopped.OUT_OF_BUDGET, was_about_to="step five")
    next_step, from_where = resume("a task")
    assert next_step == "step five"
    assert from_where.why is WhyItStopped.OUT_OF_BUDGET


# --------------------------------------------------- what will not clear


def test_a_refusal_is_not_resumed():
    """Resuming into the same wall is how a retry loop is born."""
    interrupt("a refused thing", WhyItStopped.REFUSED, was_about_to="x")
    next_step, from_where = resume("a refused thing")
    assert next_step is None
    assert from_where is not None
    assert not from_where.resumable


def test_a_refusal_stays_on_the_list_rather_than_being_taken_off():
    interrupt("a refused thing", WhyItStopped.REFUSED)
    resume("a refused thing")
    assert what_was_interrupted()["interrupted"] == 1
    assert what_was_interrupted()["resumable"] == 0


@pytest.mark.parametrize(
    "why",
    [
        WhyItStopped.ASKED_A_PERSON,
        WhyItStopped.OUT_OF_BUDGET,
        WhyItStopped.OUT_OF_TIME,
        WhyItStopped.THE_RUNTIME_STOPPED,
    ],
)
def test_every_other_reason_is_resumable(why):
    interrupt("a task", why, was_about_to="on")
    assert resume("a task")[0] == "on"


def test_resuming_takes_it_off_the_list():
    interrupt("a task", WhyItStopped.OUT_OF_TIME)
    resume("a task")
    assert what_was_interrupted()["interrupted"] == 0


def test_a_missing_checkpoint_does_not_stop_the_resume():
    """The work still knows what it was about to do."""
    channels = TheChannels()
    interrupt(
        "a task", WhyItStopped.OUT_OF_TIME, checkpoint="never taken",
        was_about_to="step three",
    )
    assert resume("a task", channels=channels)[0] == "step three"


def test_it_counts_how_often_something_was_picked_up():
    interrupt("a task", WhyItStopped.OUT_OF_TIME)
    _, one = resume("a task")
    assert one.resumed == 1


def test_the_list_reads_back_as_data():
    import json

    interrupt("a task", WhyItStopped.ASKED_A_PERSON, said="which file did you mean?")
    back = json.loads(json.dumps(what_was_interrupted()))
    assert back["each"]["a task"]["why"] == "waiting for a person"
    assert back["each"]["a task"]["said"] == "which file did you mean?"


# --- The record has to outlive the process ------------------------------------


def _in_a_fresh_process(code: str, state_root) -> str:
    """Run code in a new interpreter sharing only the state directory."""
    import os
    import subprocess
    import sys

    env = dict(os.environ)
    env["AURA_STATE_ROOT"] = str(state_root)
    env["AURA_LOG_DIR"] = str(state_root / "logs")
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        env=env,
        timeout=180,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout.strip()


def test_an_interruption_survives_the_process_that_recorded_it(tmp_path) -> None:
    """The case that matters most is the one a process-local dict cannot hold.

    'The runtime stopped' is exactly when a module-level dict has already
    gone, so a registry that lives only in memory promises a resume it cannot
    perform.
    """
    stopped = (
        "from core.state.stopping_and_starting_again import "
        "interrupt, WhyItStopped, forget_everything\n"
        "forget_everything()\n"
        "interrupt('the long report', WhyItStopped.THE_RUNTIME_STOPPED,"
        " checkpoint='cp-9', was_about_to={'step': 7})\n"
        "print('stopped')\n"
    )
    assert _in_a_fresh_process(stopped, tmp_path) == "stopped"

    picked_up = (
        "from core.state.stopping_and_starting_again import resume\n"
        "todo, one = resume('the long report')\n"
        "print(todo['step'], one.checkpoint, one.resumed)\n"
    )
    assert _in_a_fresh_process(picked_up, tmp_path) == "7 cp-9 1"

    gone = (
        "from core.state.stopping_and_starting_again import what_was_interrupted\n"
        "print(what_was_interrupted()['interrupted'])\n"
    )
    assert _in_a_fresh_process(gone, tmp_path) == "0", "resuming clears it durably"


def test_an_unreadable_registry_is_not_fatal(tmp_path, monkeypatch) -> None:
    """The thing trying to recover must not be the thing that crashes."""
    from core.state import stopping_and_starting_again as mod

    kept = tmp_path / "interruptions.json"
    kept.parent.mkdir(parents=True, exist_ok=True)
    kept.write_text("{ this is not json", encoding="utf-8")
    monkeypatch.setattr(mod, "where_it_is_kept", lambda: kept)
    assert mod.reload_from_disk() == 0
    assert mod.what_was_interrupted()["interrupted"] == 0


def test_a_reason_this_build_does_not_know_is_not_guessed_at(tmp_path, monkeypatch) -> None:
    import json

    from core.state import stopping_and_starting_again as mod

    kept = tmp_path / "interruptions.json"
    kept.parent.mkdir(parents=True, exist_ok=True)
    kept.write_text(
        json.dumps(
            {
                "schema": "aura.interruptions.v1",
                "interrupted": [
                    {"what": "a", "why": "out of time", "checkpoint": "c"},
                    {"what": "b", "why": "a reason from the future", "checkpoint": "d"},
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(mod, "where_it_is_kept", lambda: kept)
    assert mod.reload_from_disk() == 1, "the known one is read, the other is not"
    assert "a" in mod.what_was_interrupted()["each"]
    assert "b" not in mod.what_was_interrupted()["each"]


def test_the_file_never_grows_without_bound(tmp_path, monkeypatch) -> None:
    from core.state import stopping_and_starting_again as mod
    from core.state.stopping_and_starting_again import MOST_KEPT, WhyItStopped

    kept = tmp_path / "interruptions.json"
    monkeypatch.setattr(mod, "where_it_is_kept", lambda: kept)
    mod.forget_everything()
    for n in range(MOST_KEPT + 40):
        mod.interrupt(f"work {n}", WhyItStopped.OUT_OF_TIME)
    assert mod.reload_from_disk() == MOST_KEPT
    mod.forget_everything()


def test_a_write_older_than_what_landed_is_dropped(tmp_path, monkeypatch) -> None:
    """Two writers can leave the lock in one order and reach disk in the other."""
    from core.state import stopping_and_starting_again as mod

    kept = tmp_path / "interruptions.json"
    monkeypatch.setattr(mod, "where_it_is_kept", lambda: kept)
    mod.forget_everything()
    mod._write(500, '{"schema": "aura.interruptions.v1", "interrupted": []}')
    before = kept.read_text(encoding="utf-8")
    mod._write(499, '{"schema": "aura.interruptions.v1", "interrupted": [{"what": "stale"}]}')
    assert kept.read_text(encoding="utf-8") == before, "the older write undid a stop"
    mod.forget_everything()


def test_the_report_says_it_survives_rather_than_leaving_it_to_be_assumed() -> None:
    from core.state.stopping_and_starting_again import what_was_interrupted

    seen = what_was_interrupted()
    assert seen["survives_the_process"] is True
    assert seen["kept_at"].endswith("interruptions.json")


def test_forgetting_everything_forgets_the_write_watermark(tmp_path, monkeypatch) -> None:
    """The counter that decides whether anything is written must reset too.

    `_WRITTEN` gates every future write. A test that wrote generation 500 —
    which the stale-write test does on purpose — left every later test's
    writes silently dropped, because `_write` returns without touching disk
    and without saying so. Dropping a stale write is its job; the state that
    made every write look stale was the leak.

    The symptom was a test asserting 200 interruptions and reading 0, in one
    random order out of five, in a file where the two tests are eleven apart.
    """
    from core.state import stopping_and_starting_again as mod
    from core.state.stopping_and_starting_again import MOST_KEPT, WhyItStopped

    kept = tmp_path / "interruptions.json"
    monkeypatch.setattr(mod, "where_it_is_kept", lambda: kept)

    mod._write(500, '{"schema": "aura.interruptions.v1", "interrupted": []}')
    assert mod._WRITTEN == 500

    mod.forget_everything()
    assert mod._WRITTEN < 500, "the watermark survived forget_everything"

    mod.interrupt("something after the high watermark", WhyItStopped.OUT_OF_TIME)
    assert mod.reload_from_disk() == 1, "a write after forgetting was dropped"
    mod.forget_everything()


def test_the_record_of_a_stop_is_written_under_a_governed_scope() -> None:
    """An ungoverned internal write is refused by the live runtime.

    The one thing that goes missing would be the record of a stop, which is
    exactly when nobody is watching the log.
    """
    import inspect

    from core.state import stopping_and_starting_again as mod

    source = inspect.getsource(mod._write)
    assert "local_internal_governed_scope" in source
    assert source.index("local_internal_governed_scope") < source.index("write_text")


def test_the_latest_work_stopped_for_someone_is_found_until_it_goes_on(tmp_path, monkeypatch):
    """What a turn saying go on is about: work of hers stopped for the person at the machine, the latest first, and none
    once it has gone on."""
    import core.state.stopping_and_starting_again as stops

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    stops.reload_from_disk()
    stops.interrupt("her game in a board app", stops.WhyItStopped.SOMEONE_CAME)
    stops.interrupt("a long build", stops.WhyItStopped.OUT_OF_TIME)
    found = stops.latest_resumable(stops.WhyItStopped.SOMEONE_CAME)
    assert found is not None and found.what == "her game in a board app"
    assert stops.latest_resumable().what == "a long build"
    stops.resume("her game in a board app")
    assert stops.latest_resumable(stops.WhyItStopped.SOMEONE_CAME) is None
    stops.forget_everything()


def test_an_older_slow_publication_cannot_restore_an_obsolete_interruption(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from types import SimpleNamespace

    from core.state import stopping_and_starting_again as stops

    kept = tmp_path / "interruptions.json"
    monkeypatch.setattr(stops, "where_it_is_kept", lambda: kept)
    started = Event()
    release = Event()
    published_newer = Event()

    def write(target, body, **_):
        if "original pause" in body:
            started.set()
            assert release.wait(3)
        else:
            published_newer.set()
        target.write_text(body, encoding="utf-8")

    gateway = SimpleNamespace(ensure_directory=lambda *args, **kwargs: None, write_text=write)
    monkeypatch.setattr("core.runtime.file_write_gateway.get_file_write_gateway", lambda: gateway)

    with ThreadPoolExecutor(max_workers=2) as pool:
        older = pool.submit(interrupt, "a task", WhyItStopped.OUT_OF_TIME, was_about_to="original pause")
        try:
            assert started.wait(3)
            newer = pool.submit(interrupt, "a task", WhyItStopped.SOMEONE_CAME, was_about_to="next pause")
            assert not published_newer.wait(0.1)
        finally:
            release.set()
        older.result(timeout=3)
        later = newer.result(timeout=3)

    assert stops.reload_from_disk() == 1
    loaded = stops.latest_resumable()
    assert loaded is not None and loaded.was_about_to == later.was_about_to


def test_an_in_progress_restore_neither_duplicates_it_nor_consumes_a_newer_stop(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from types import SimpleNamespace

    from core.state import stopping_and_starting_again as stops

    monkeypatch.setattr(stops, "where_it_is_kept", lambda: tmp_path / "interruptions.json")
    started = Event()
    release = Event()

    def restore(checkpoint):
        assert checkpoint == "first checkpoint"
        started.set()
        assert release.wait(3)

    first = interrupt("a task", WhyItStopped.OUT_OF_TIME, checkpoint="first checkpoint")
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(resume, "a task", channels=SimpleNamespace(restore=restore), expected=first)
        try:
            assert started.wait(3)
            assert resume("a task") == (None, None)
            later = interrupt("a task", WhyItStopped.SOMEONE_CAME, was_about_to="new next action")
        finally:
            release.set()
        assert pending.result(timeout=3) == (None, None)

    assert stops.latest_resumable() is later
    assert resume("a task", expected=first) == (None, None)
    assert resume("a task", expected=later) == ("new next action", later)
