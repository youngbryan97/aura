"""Before she takes a draft of hers into the source she runs on, her own yes asks the gates (Master Todo F05).

Her check_draft runs the test files a draft changed or named, so a draft that changed only a module and named no test
passed on compile and lint alone and went in. Her yes now asks the tests that name each module she changed, the smoke
suite, lint, layering and the writing gate, in her workspace, and keeps what each said with the merge.
"""
from __future__ import annotations

import asyncio

import pytest

from core.agency import her_goal_at_work as work
from tests.test_her_goal_is_worked_by_her import GOAL, NEW_TEST, _git, _AWorker, her_source  # noqa: F401


def _a_draft_of_hers():
    return _AWorker([[
        ("edit_draft", {"path": "core/more_notes.py", "old_text": "", "new_text": "MORE = []\n"}),
        ("edit_draft", {"path": "tests/test_notes.py", "old_text": "", "new_text": NEW_TEST}),
        ("check_draft", {}),
        ("offer_draft", {"summary": "A first test."}),
    ]])


def writes_verdict(argv, verdict: str) -> None:
    """What a judging gate writes as data, where its argv names the file: what her yes decides by."""
    import json
    from pathlib import Path

    if "--result" in argv:
        Path(argv[argv.index("--result") + 1]).write_text(json.dumps({
            "commit": argv[argv.index("--commit") + 1], "verdict": verdict,
        }))


@pytest.fixture
def gates_asked(her_source, monkeypatch):
    asked: list[list[str]] = []
    failing: set[str] = set()

    def run(argv, *, cwd, env, seconds=0.0):
        asked.append(list(argv))
        name = "tests" if "pytest" in argv else argv[-1]
        return (name not in failing, f"{name} said this")

    monkeypatch.setattr(work, "_run_a_gate", run)
    return asked, failing


def test_her_yes_takes_a_draft_that_passes_every_gate_and_keeps_what_they_said(her_source, gates_asked):
    asked, _failing = gates_asked
    record = asyncio.run(work.work_a_while(GOAL, works=_a_draft_of_hers()))
    assert record.status == work.MERGED
    gates = work.load(record.slug).offer["gates"]
    assert work.load(record.slug).offer["gates_commit"] == record.offer["commit"]
    assert list(gates) == ["tests", "smoke", "lint", "layering", "writing", "governance-lint", "deps-check"], \
        "in the order given"
    assert all(gate["passed"] for gate in gates.values())
    assert [argv[-1] for argv in asked[1:]] == ["smoke", "lint", "layering", "writing", "governance-lint",
                                                 "deps-check"]
    assert (her_source / "core" / "more_notes.py").exists()


def test_the_outside_check_is_asked_last_and_its_refusal_sends_the_draft_back(her_source, monkeypatch):
    """Replayed on 18 November 2026 it refused her overfit 052670e4a, which every other gate had passed."""
    (her_source / "outside_bar").mkdir()
    (her_source / "outside_bar" / "verify_change.py").write_text("")
    asked: list[list[str]] = []

    def run(argv, *, cwd, env, seconds=0.0):
        asked.append(list(argv))
        refused = any(part.endswith("verify_change.py") for part in argv)
        writes_verdict(argv, "REFUSED" if refused else "HELD")
        return (not refused, "did not hold: an input that worked gives another value" if refused else "fine")

    monkeypatch.setattr(work, "_run_a_gate", run)
    record = asyncio.run(work.work_a_while(GOAL, works=_a_draft_of_hers()))
    assert record.status == work.WORKING and not (her_source / "core" / "more_notes.py").exists()
    assert "outside-check failed" in record.said[-1]["words"] and "gives another value" in record.said[-1]["words"]
    assert any(part.endswith("verify_change.py") for part in asked[-1]), "after every other gate"


def test_gates_read_the_offered_bytes_when_the_draft_workspace_changes(her_source, monkeypatch):
    work.MEASURING_HOLD.write_text("measuring")
    record = asyncio.run(work.work_a_while(GOAL, works=_a_draft_of_hers()))
    work.MEASURING_HOLD.unlink()
    offered = record.offer["commit"]
    committed_files = work._git("diff", "--name-only", record.base, offered, cwd=record.workspace).stdout.splitlines()
    assert {"core/more_notes.py", "tests/test_notes.py"} <= set(committed_files)
    record.offer["files"] = []
    work._write_now(record)
    (record.workspace / "core" / "more_notes.py").write_text("MORE = ['uncommitted']\n")
    (record.workspace / "tests" / "test_uncommitted.py").write_text("raise RuntimeError()\n")
    checkouts = []

    def run(argv, *, cwd, env, seconds=0.0):
        checkouts.append(cwd)
        assert work._git("rev-parse", "HEAD", cwd=cwd).stdout.strip() == offered
        assert (cwd / "core" / "more_notes.py").read_text() == "MORE = []\n"
        assert not (cwd / "tests" / "test_uncommitted.py").exists()
        return True, ""

    ask = work.the_gates_her_yes_asks

    def ask_about_actual_changes(candidate):
        assert candidate.offer["files"] == committed_files
        return ask(candidate)

    monkeypatch.setattr(work, "_run_a_gate", run)
    monkeypatch.setattr(work, "the_gates_her_yes_asks", ask_about_actual_changes)
    assert work.take_it_herself(record.slug)["ok"]
    assert work.load(record.slug).offer["files"] == committed_files
    assert checkouts and all(not path.exists() for path in checkouts)
    assert (record.workspace / "core" / "more_notes.py").read_text() == "MORE = ['uncommitted']\n"
    assert (her_source / "core" / "more_notes.py").read_text() == "MORE = []\n"


def test_a_replaced_offer_cannot_inherit_passing_gates(her_source, monkeypatch):
    work.MEASURING_HOLD.write_text("measuring")
    record = asyncio.run(work.work_a_while(GOAL, works=_a_draft_of_hers()))
    work.MEASURING_HOLD.unlink()
    _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "new offer",
         cwd=record.workspace)
    changed = work._git("rev-parse", "HEAD", cwd=record.workspace).stdout.strip()

    def finish_check(stale):
        assert stale.offer["commit"] != changed
        latest = work.load(record.slug)
        latest.offer["commit"] = changed
        work._write_now(latest)
        return {"tests": {"passed": True, "finished": True}}

    monkeypatch.setattr(work, "the_gates_her_yes_asks", finish_check)
    answer = work.take_it_herself(record.slug)
    assert answer["ok"] is False
    assert work.load(record.slug).offer["commit"] == changed
    assert not (her_source / "core" / "more_notes.py").exists()


def test_a_gate_that_fails_sends_the_draft_back_to_her_with_its_words(her_source, gates_asked):
    asked, failing = gates_asked
    failing.add("smoke")
    record = asyncio.run(work.work_a_while(GOAL, works=_a_draft_of_hers()))
    assert record.status == work.WORKING
    assert not (her_source / "core" / "more_notes.py").exists(), "nothing went into the source she runs on"
    assert "smoke failed" in record.said[-1]["words"] and "smoke said this" in record.said[-1]["words"]
    assert list(work.load(record.slug).offer["gates"]) == ["tests", "smoke"], "the gates stop at the first that fails"
    assert all("lint" not in argv for argv in asked)


def test_the_tests_of_a_changed_module_are_found_where_they_name_it(her_source):
    (her_source / "tests").mkdir(exist_ok=True)
    (her_source / "tests" / "test_counting.py").write_text("from core.notes import note_count\n")
    (her_source / "tests" / "test_other.py").write_text("import json\n")
    _git("-c", "user.name=t", "-c", "user.email=t@t", "add", "tests", cwd=her_source)
    assert work.tests_that_touch(["core/notes.py"], her_source) == ["tests/test_counting.py"]
    assert work.tests_that_touch(["tests/test_new.py", "README.md"], her_source) == ["tests/test_new.py"]


def test_a_test_that_imports_the_module_beside_another_is_found_too(her_source):
    """LIVE 26 November 2026 her mend of _coerce_argv made the refusal its contract test asserts dead, and neither her
    repair nor this gate ran that test: it imports ``from core.runtime import shutdown_coordinator,
    subprocess_gateway``, which holds neither the module's dotted name nor its path."""
    (her_source / "tests").mkdir(exist_ok=True)
    (her_source / "tests" / "test_contract.py").write_text("from core import other, notes\n")
    (her_source / "tests" / "test_spread.py").write_text("from core import (\n    other,\n    notes,\n)\n")
    (her_source / "tests" / "test_says_it.py").write_text("notes = 'a word, not an import'\n")
    _git("-c", "user.name=t", "-c", "user.email=t@t", "add", "tests", cwd=her_source)
    assert work.tests_that_touch(["core/notes.py"], her_source) == ["tests/test_contract.py", "tests/test_spread.py"]


def test_a_stalled_mend_reopens_only_for_changed_dependencies_from_the_checked_revisions(her_source, monkeypatch):
    from core.agency import mending_a_fault_of_hers as mending

    monkeypatch.setattr(work, "source_root", lambda: her_source)
    tests = her_source / "tests"
    tests.mkdir(exist_ok=True)
    guarding = tests / "test_guarding.py"
    unrelated = tests / "test_unrelated.py"
    guarding.write_text("from core import another, notes\n")
    unrelated.write_text("from core import another\n")

    def commit(message):
        _git("add", "tests", cwd=her_source)
        _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", message, cwd=her_source)
        return work.source_head()

    prior = commit("record guards")
    unrelated.write_text("from core import another\nassert another is not None\n")
    changed = commit("edit an unrelated guard")
    root = work.GoalRecord(goal="count", slug="count", stalled_on=prior)
    # An uncommitted modification to the live worktree must not supply evidence.
    unrelated.write_text("from core import notes\n")
    assert not mending._what_it_stalled_on_has_moved(root, "core/notes.py", changed)
    unrelated.write_text("from core import another\nassert another is not None\n")
    guarding.unlink()
    removed = commit("remove relevant guard")
    assert mending._what_it_stalled_on_has_moved(root, "core/notes.py", removed)


def test_a_gate_runs_through_the_subprocess_gateway_in_a_governed_scope(tmp_path, monkeypatch):
    import core.runtime.subprocess_gateway as gateway
    from core.governance_context import get_active_governance

    seen = {}

    class Gateway:
        def run(self, argv, **kwargs):
            seen.update(kwargs, argv=list(argv), token=get_active_governance())
            return type("Done", (), {"returncode": 0, "stdout": "ok", "stderr": ""})()

    monkeypatch.setattr(gateway, "get_subprocess_gateway", lambda: Gateway())
    passed, tail = work._run_a_gate(["make", "lint"], cwd=tmp_path, env={})
    assert passed and tail == "ok"
    assert seen["source"] == "her_goal_at_work.gate" and seen["timeout"] == work.GATE_SECONDS
    assert seen["token"] is not None, "inside a governed scope, so a live runtime does not refuse it"


def _the_outside_check_doubts(monkeypatch, her_source):
    (her_source / "outside_bar").mkdir(exist_ok=True)
    (her_source / "outside_bar" / "verify_change.py").write_text("")

    def run(argv, *, cwd, env, seconds=0.0):
        doubted = any(part.endswith("verify_change.py") for part in argv)
        writes_verdict(argv, "PROBATION" if doubted else "HELD")
        return (True, "on probation: its behaviour changed beside the input it pins" if doubted else "fine")

    monkeypatch.setattr(work, "_run_a_gate", run)


def test_a_change_her_checks_cannot_settle_lands_on_probation_without_asking_anyone(her_source, monkeypatch):
    _the_outside_check_doubts(monkeypatch, her_source)
    record = asyncio.run(work.work_a_while(GOAL, works=_a_draft_of_hers()))
    assert record.status == work.MERGED and work.load(record.slug).offer["on_probation"] is True
    assert work.change_on_probation().slug == record.slug


def test_only_one_change_stands_on_probation_at_a_time(her_source, monkeypatch):
    _the_outside_check_doubts(monkeypatch, her_source)
    first = asyncio.run(work.work_a_while(GOAL, works=_a_draft_of_hers()))
    monkeypatch.setattr(work, "change_on_probation", lambda: first)
    second = asyncio.run(work.work_a_while("Add another note.", works=_AWorker([[
        ("edit_draft", {"path": "core/other_notes.py", "old_text": "", "new_text": "OTHER = []\n"}),
        ("edit_draft", {"path": "tests/test_other_notes.py", "old_text": "", "new_text": NEW_TEST}),
        ("check_draft", {}), ("offer_draft", {"summary": "Another."})]])))
    assert second.status == work.OFFERED and not (her_source / "core" / "other_notes.py").exists()


@pytest.mark.parametrize(("verdicts", "kept"), [(["HELD"], True), (["REGRESSED"], False), (["HELD", "REGRESSED"], False)])
def test_the_outside_benchmarks_settle_a_change_on_probation(her_source, monkeypatch, verdicts, kept):
    _the_outside_check_doubts(monkeypatch, her_source)
    record = asyncio.run(work.work_a_while(GOAL, works=_a_draft_of_hers()))
    taken: list = []
    monkeypatch.setattr(work, "verdicts_on", lambda _commit, _root: verdicts)
    monkeypatch.setattr(work, "other_changes_measured_with", lambda _commit, _root: [])
    monkeypatch.setattr(work, "take_it_back", lambda slug, why: (taken.append(slug), {"ok": True})[1])
    settled = work.settle_probation()
    assert settled[0]["status"] == ("kept after probation" if kept else "taken back")
    assert taken == ([] if kept else [record.slug])
    assert (work.change_on_probation() is None) is kept


def test_with_no_measurement_yet_a_change_stays_on_probation(her_source, monkeypatch):
    _the_outside_check_doubts(monkeypatch, her_source)
    asyncio.run(work.work_a_while(GOAL, works=_a_draft_of_hers()))
    monkeypatch.setattr(work, "verdicts_on", lambda _commit, _root: [])
    assert work.settle_probation() == [] and work.change_on_probation() is not None


@pytest.mark.parametrize(("words", "verdict", "on_probation"), [
    ("on probation: worded as a doubt", "HELD", False),
    ("all fine, nothing to say", "PROBATION", True),
    ("all fine, nothing to say", None, None),
])
def test_her_yes_decides_by_the_verdict_written_and_not_by_the_words_printed(her_source, monkeypatch, words, verdict,
                                                                            on_probation):
    """A doubt was read off "on probation:" in a gate's last printed lines, so a change of wording, a truncated tail or
    a line of logging changed what her yes decided. A missing receipt keeps the offer pending."""
    (her_source / "outside_bar").mkdir(exist_ok=True)
    (her_source / "outside_bar" / "verify_change.py").write_text("")

    def run(argv, *, cwd, env, seconds=0.0):
        if any(part.endswith("verify_change.py") for part in argv) and verdict is not None:
            writes_verdict(argv, verdict)
        elif "core.self_modification.her_real_calls" in argv:
            writes_verdict(argv, "NOT_APPLICABLE")
        return (True, words)

    monkeypatch.setattr(work, "_run_a_gate", run)
    record = asyncio.run(work.work_a_while(GOAL, works=_a_draft_of_hers()))
    retained = work.load(record.slug)
    if on_probation is None:
        assert retained.status == work.OFFERED
        assert not (her_source / "core" / "more_notes.py").exists()
    else:
        assert retained.status == work.MERGED
        assert bool(retained.offer.get("on_probation")) is on_probation


def test_a_gate_stopped_before_it_finished_judges_nothing_and_her_draft_stays_offered(her_source, monkeypatch):
    """LIVE 20 November 2026 a restart of her runtime killed her writing gate mid-run ("make: *** [writing]
    Terminated: 15"), and the draft was sent back to her as failing it; its next try stalled."""
    stopped = [True]

    def run(argv, *, cwd, env, seconds=0.0):
        if argv[-1] == "writing" and stopped[0]:
            return (None, "make: *** [writing] Terminated: 15")
        return (True, "fine")

    monkeypatch.setattr(work, "_run_a_gate", run)
    record = asyncio.run(work.work_a_while(GOAL, works=_a_draft_of_hers()))
    assert record.status == work.OFFERED, "a gate that judged nothing leaves the draft as it was"
    assert not any("writing failed" in said["words"] for said in record.said)
    assert not (her_source / "core" / "more_notes.py").exists()
    stopped[0] = False
    assert work.take_it_herself(record.slug)["ok"] is True, "asked again, it is taken"
    assert (her_source / "core" / "more_notes.py").exists()


def test_a_gate_killed_by_a_signal_or_out_of_time_is_one_that_did_not_finish(monkeypatch, tmp_path):
    import subprocess
    from types import SimpleNamespace

    import core.runtime.subprocess_gateway as gateway

    class _Killed:
        def run(self, argv, **_kwargs):
            return SimpleNamespace(returncode=-15, stdout="", stderr="make: *** [writing] Terminated: 15")

    class _OutOfTime:
        def run(self, argv, **_kwargs):
            raise subprocess.TimeoutExpired(argv, 2400.0)

    monkeypatch.setattr(gateway, "get_subprocess_gateway", lambda: _Killed())
    assert work._run_a_gate(["make", "writing"], cwd=tmp_path, env={})[0] is None
    monkeypatch.setattr(gateway, "get_subprocess_gateway", lambda: _OutOfTime())
    assert work._run_a_gate(["make", "writing"], cwd=tmp_path, env={}) == (None, "stopped after 2400 s")


def test_a_draft_her_source_moved_past_is_carried_onto_it_before_a_gate_is_asked(her_source, gates_asked):
    """LIVE 26 November 2026: her yes asked every gate of her morphogenesis draft, the outside check among them, on each
    pass for hours, and each time approve said only that her source had moved past the draft."""
    asked, _failing = gates_asked
    work.MEASURING_HOLD.write_text("measuring")
    record = asyncio.run(work.work_a_while(GOAL, works=_a_draft_of_hers()))
    assert record.status == work.OFFERED and asked == [], "held while she was measured"
    offered = record.offer["commit"]
    work.MEASURING_HOLD.unlink()
    (her_source / "core" / "other.py").write_text("OTHER = 1\n")
    _git("-c", "user.name=t", "-c", "user.email=t@t", "add", "core/other.py", cwd=her_source)
    _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "her source moves on", cwd=her_source)
    moved_to = work.source_head()
    done = work.take_it_herself(record.slug)
    kept = work.load(record.slug)
    assert done.get("ok") is not False and kept.status == work.MERGED, done
    assert kept.offer["commit"] != offered and kept.offer["asked_on"] == moved_to
    assert asked, "the gates were asked of the draft as it lands"
    assert (her_source / "core" / "more_notes.py").exists() and (her_source / "core" / "other.py").exists()
    assert any("on my source as it is now" in entry["words"] for entry in kept.said)


def test_a_draft_that_cannot_be_carried_onto_her_source_goes_back_to_her(her_source, gates_asked, monkeypatch):
    asked, _failing = gates_asked
    work.MEASURING_HOLD.write_text("measuring")
    record = asyncio.run(work.work_a_while(GOAL, works=_a_draft_of_hers()))
    work.MEASURING_HOLD.unlink()
    (her_source / "core" / "other.py").write_text("OTHER = 1\n")
    _git("-c", "user.name=t", "-c", "user.email=t@t", "add", "core/other.py", cwd=her_source)
    _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "her source moves on", cwd=her_source)
    monkeypatch.setattr(work, "brought_up", lambda record, head: "")
    done = work.take_it_herself(record.slug)
    kept = work.load(record.slug)
    assert done == {"ok": False, "why": "her draft could not be carried onto the source she runs on"}
    assert kept.status == work.WORKING and asked == [], "no gate is asked of a draft that cannot land"
    assert "could not be carried" in kept.said[-1]["words"]


@pytest.mark.parametrize("bad_receipt", ["wrong_commit", "conflicting_exit"])
def test_a_judging_receipt_is_bound_to_the_exact_offer_and_process_result(her_source, monkeypatch, bad_receipt):  # noqa: F811
    import json
    from pathlib import Path

    (her_source / "outside_bar").mkdir()
    (her_source / "outside_bar" / "verify_change.py").write_text("")
    checks = []
    fault = bad_receipt

    def run(argv, *, cwd, env, seconds=0.0):
        if "--result" in argv:
            path = Path(argv[argv.index("--result") + 1])
            checks.append(path.parent)
            commit = argv[argv.index("--commit") + 1]
            if fault == "wrong_commit":
                commit = "0" * 40
            path.write_text(json.dumps({
                "commit": commit, "verdict": "REFUSED" if fault == "conflicting_exit" else "HELD",
            }))
        return True, "exited successfully"

    monkeypatch.setattr(work, "_run_a_gate", run)
    record = asyncio.run(work.work_a_while(GOAL, works=_a_draft_of_hers()))
    assert record.status == work.OFFERED and not (her_source / "core" / "more_notes.py").exists()
    assert checks and all(not path.exists() for path in checks)

    fault = ""
    assert work.take_it_herself(record.slug)["ok"] is True
    assert (her_source / "core" / "more_notes.py").exists()
    assert all(not path.exists() for path in checks)
