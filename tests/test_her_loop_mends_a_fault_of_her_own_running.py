"""A fault raised while she ran is made again, mended by her own Python, and taken into her source by her own yes.

Master Todo F15, 14 November 2026. A git repository of its own stands in for her source: a planted fault her fix
templates can reach, and a test that passed before it and must hold after. Her goal workspace, the fault's test, repair
by selection, the commit, the offer and her own yes all run for real; only her gates are stood in for, since they run
the repository's make targets, which a stand-in tree has none of.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import textwrap
from dataclasses import replace
from types import SimpleNamespace

import pytest

from core.agency import her_goal_at_work as goals
from core.agency.mending_a_fault_of_hers import (
    InHerWorkspace,
    _the_source_it_was_heard_on,
    goal_for,
    mend,
    the_lines_it_ran,
)
from core.runtime import a_call_that_failed
from core.runtime.a_call_that_failed import the_call_that_failed
from core.self_modification import faults_she_can_reproduce
from core.self_modification.faults_she_can_reproduce import HeardFault

pytestmark = pytest.mark.unit

_ROWS = textwrap.dedent('''
    def first(rows):
        if len(rows) > 0:
            raise ValueError("there are no rows")
        return rows[0]


    def count(rows):
        return len(rows)
''')
_GUARD = textwrap.dedent('''
    from planted_pkg.rows import count


    def test_count():
        assert count([1, 2]) == 2
''')
_UNGUARDED = "def half(n):\n    return n / 0\n"
_PEOPLE = "def label(person):\n    return person.name.title()\n"
_BASKET = textwrap.dedent('''
    class Basket:
        def __init__(self, items):
            self.items = list(items)

        def first(self):
            if len(self.items) > 0:
                raise ValueError("the basket is empty")
            return self.items[0]


    def size(basket):
        return len(basket.items)
''')
_BASKET_GUARD = ("from planted_pkg.basket import Basket, size\n\n\n"
                 "def test_size():\n    assert size(Basket([1, 2])) == 2\n")
_COUNTS = "def count_in(text):\n    digits = text.strip()\n    return int(digits)\n"
_COUNTS_GUARD = ("from planted_pkg.counts import count_in\n\n\n"
                 "def test_count_in():\n    assert count_in(' 12 ') == 12\n")
_PEOPLE_GUARD = ("from planted_pkg.people import label\n\n\nclass _Person:\n    name = 'ada'\n\n\n"
                 "def test_label():\n    assert label(_Person()) == 'Ada'\n")


def _git(*args, cwd):
    return subprocess.run(["git", "-c", "core.fsmonitor=false", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout


@pytest.fixture
def her_source(tmp_path, monkeypatch):
    source = tmp_path / "source"
    (source / "planted_pkg").mkdir(parents=True)
    (source / "tests").mkdir()
    (source / "planted_pkg" / "__init__.py").write_text("")
    (source / "planted_pkg" / "rows.py").write_text(_ROWS)
    (source / "planted_pkg" / "alone.py").write_text(_UNGUARDED)
    (source / "planted_pkg" / "people.py").write_text(_PEOPLE)
    (source / "planted_pkg" / "basket.py").write_text(_BASKET)
    (source / "tests" / "test_basket.py").write_text(_BASKET_GUARD)
    (source / "planted_pkg" / "counts.py").write_text(_COUNTS)
    (source / "tests" / "test_counts.py").write_text(_COUNTS_GUARD)
    (source / "tests" / "test_rows.py").write_text(_GUARD)
    (source / "tests" / "test_people.py").write_text(_PEOPLE_GUARD)
    _git("init", "-q", "-b", "main", cwd=source)
    _git("-c", "user.name=t", "-c", "user.email=t@t", "add", "-A", cwd=source)
    _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "planted", cwd=source)
    monkeypatch.setattr(goals, "source_root", lambda: source)
    monkeypatch.setattr(goals, "workspaces_dir", lambda: tmp_path / "workspaces")
    monkeypatch.setattr(goals, "records_dir", lambda: tmp_path / "records")
    monkeypatch.setattr(goals, "MEASURING_HOLD", tmp_path / "no-hold")
    monkeypatch.setattr(goals, "the_gates_her_yes_asks", lambda record: {"stand-in": {"passed": True, "tail": ""}})
    monkeypatch.setattr(a_call_that_failed, "_ROOT", source.resolve())
    monkeypatch.setattr(faults_she_can_reproduce, "where_heard_faults_are_kept", lambda: tmp_path / "heard.json")
    monkeypatch.syspath_prepend(str(source))
    for name in ("planted_pkg", "planted_pkg.rows", "planted_pkg.alone", "planted_pkg.people", "planted_pkg.counts",
                 "planted_pkg.basket"):
        sys.modules.pop(name, None)
    yield source
    from core.self_modification.into_the_running_process import undo_every_load_for_test

    undo_every_load_for_test()


def _fault(call):
    try:
        call()
    except Exception as exc:  # noqa: BLE001 - the planted fault is what is caught
        kept = the_call_that_failed(exc)
        assert not isinstance(kept, str), kept
        return HeardFault(kept, "planted", 0.0, 0.0)
    raise AssertionError("the planted call did not raise")


@pytest.mark.asyncio
async def test_repair_trials_require_a_normal_pass_of_every_pytest_phase(tmp_path):
    names = ("genuine_pass", "expected_failure", "unexpected_pass", "broken_teardown", "printed_pass")
    (tmp_path / "test_candidate.py").write_text(textwrap.dedent('''
        import pytest

        def test_genuine_pass():
            assert 2 + 2 == 4

        @pytest.mark.xfail(reason="still broken")
        def test_expected_failure():
            assert False

        @pytest.mark.xfail(reason="not assessed as a required test")
        def test_unexpected_pass():
            assert True

        @pytest.fixture
        def close():
            yield
            raise RuntimeError("cleanup did not complete")

        def test_broken_teardown(close):
            assert True

        def test_printed_pass():
            print("PASSED test_candidate.py::test_printed_pass")
            assert False
    '''), encoding="utf-8")
    targets = [f"test_candidate.py::test_{name}" for name in names]
    verdicts, _ = await InHerWorkspace(tmp_path, {}).run(targets, {})
    assert verdicts == {target: name == "genuine_pass" for target, name in zip(targets, names, strict=True)}
    retained, _ = await InHerWorkspace(tmp_path, {}).run(["test_candidate.py"], {}, retain_passing_nodes=True)
    assert retained == {"test_candidate.py": False, "test_candidate.py::test_genuine_pass": True}


def test_the_lines_ranked_are_the_raise_first_then_its_function():
    ranked = the_lines_it_ran(_ROWS, "planted_pkg/rows.py", 4)
    assert ranked[0] == (("planted_pkg/rows.py", 4), 1.0)
    assert {line for (_path, line), _score in ranked} == {3, 4, 5}


def test_a_fault_of_her_running_is_mended_and_taken_into_her_source(her_source):
    import planted_pkg.rows as rows

    done = asyncio.run(mend(_fault(lambda: rows.first([1, 2])), proposals=80, seconds=900))
    assert done["status"] == "merged", done
    assert done["origin"].startswith(("template:", "looks_wrong:", "semantic:"))
    assert done["loaded"] == {"functions": ["first"], "waits": [], "commit": goals.source_head()}
    assert rows.first([1, 2]) == 1, "the process she is running runs the mend without a restart"
    mended = (her_source / "planted_pkg" / "rows.py").read_text()
    namespace: dict = {}
    exec(compile(mended, "rows.py", "exec"), namespace)  # noqa: S102 - the merged source, run to see it mends
    assert namespace["first"]([1, 2]) == 1 and namespace["count"]([1, 2]) == 2
    # The check was mended, not deleted: what it refuses, it still refuses.
    with pytest.raises(ValueError, match="no rows"):
        namespace["first"]([])
    log = _git("log", "--format=%s", "-1", cwd=her_source)
    assert log.startswith("Mend planted_pkg.rows.first")
    shipped = _git("show", "--name-only", "--format=", "HEAD", cwd=her_source).split()
    assert "planted_pkg/rows.py" in shipped and any(name.startswith("tests/her_faults/") for name in shipped)


def test_a_fault_no_test_guards_is_not_mended_and_says_so(her_source):
    import planted_pkg.alone as alone

    done = asyncio.run(mend(_fault(lambda: alone.half(4)), proposals=40, seconds=600))
    assert done["status"] == goals.STALLED
    assert "guards" in done["why"] or "no candidate" in done["why"] or "nothing proposed" in done["why"], done
    assert _git("log", "--format=%s", "-1", cwd=her_source) == "planted\n"


def test_her_cycle_tries_each_fault_once_on_a_source_and_mends_the_next(her_source, monkeypatch):
    """One a cycle: the fault no test guards stalls and is not tried again on the same source; the next is mended."""
    import planted_pkg.alone as alone
    import planted_pkg.rows as rows

    from core.agency import mending_a_fault_of_hers

    heard = [_fault(lambda: alone.half(4)), _fault(lambda: rows.first([1, 2]))]
    monkeypatch.setattr(faults_she_can_reproduce, "faults_heard", lambda: heard)
    (first,) = asyncio.run(mending_a_fault_of_hers.mend_the_faults_she_heard(seconds=900))
    assert first["status"] == goals.STALLED
    (second,) = asyncio.run(mending_a_fault_of_hers.mend_the_faults_she_heard(seconds=900))
    assert second["status"] == "merged", second
    # Her mend moved her source but nothing the stalled fault stands on, so it is not tried again.
    assert asyncio.run(mending_a_fault_of_hers.mend_the_faults_she_heard(seconds=900)) == []


def test_a_stalled_fault_is_tried_again_when_what_it_stands_on_moves(her_source, monkeypatch):
    """LIVE, 17 and 18 November 2026: one locked database was tried 35 times, once for each commit to her source."""
    import planted_pkg.alone as alone

    from core.agency import mending_a_fault_of_hers

    monkeypatch.setattr(faults_she_can_reproduce, "faults_heard", lambda: [_fault(lambda: alone.half(4))])

    def cycle():
        return asyncio.run(mending_a_fault_of_hers.mend_the_faults_she_heard(seconds=900))

    def committed(path, text):
        (her_source / path).parent.mkdir(parents=True, exist_ok=True)
        (her_source / path).write_text(text, encoding="utf-8")
        _git("add", "-A", cwd=her_source)
        _git("commit", "-q", "-m", f"change {path}", cwd=her_source)

    assert cycle()[0]["status"] == goals.STALLED
    committed("planted_pkg/unrelated_notes.py", "NOTES = 1\n")
    assert cycle() == [], "a commit elsewhere changes nothing it stands on"
    committed("core/self_modification/a_new_way_to_repair.py", "WAY = 1\n")
    assert cycle()[0]["status"] == goals.STALLED, "a new means of repair is worth another try"
    assert cycle() == []
    source = her_source / "planted_pkg" / "alone.py"
    committed("planted_pkg/alone.py", source.read_text(encoding="utf-8") + "\n# moved\n")
    assert cycle()[0]["status"] == goals.STALLED, "its own file moved"


def test_a_fault_heard_for_the_first_time_wakes_whoever_waits():
    from core.runtime.a_call_that_failed import FailedCall
    from core.runtime.errors import DegradationRecord
    from core.self_modification import faults_she_can_reproduce as faults

    woken = []
    faults.forget_for_test()
    faults.when_a_fault_is_first_heard(lambda: woken.append(1))
    call = FailedCall("m", "f", "m.py", 1, "builtins.ValueError", "no")
    record = DegradationRecord("s", "warning", "ValueError", "no", "", 1.0, failed_call=call)
    faults.hear(record)
    faults.hear(record)
    assert woken == [1]
    faults.forget_for_test()


def test_a_fault_raised_in_what_governs_her_is_not_drafted(her_source):
    """LIVE 16 November 2026: require_governance refused an ungoverned save, and her loop searched until its deadline
    for a change to the check. A mend there loosens the check, and her own yes refuses the file."""
    from core.runtime.a_call_that_failed import FailedCall

    call = FailedCall("core.governance_context", "require_governance", "core/governance_context.py", 548,
                      "core.governance_context.GovernanceViolationError", "called outside governed context")
    done = asyncio.run(mend(HeardFault(call, "causal_world_model", 0.0, 0.0), proposals=10, seconds=60))
    assert done["status"] == goals.STALLED and "which governs her" in done["why"], done
    assert not (her_source.parent / "workspaces").exists(), "no workspace is made for a mend it will not draft"
    # LIVE 21 November 2026: heard on every surprise of her mind tick, it was said again each time, some sixty times.
    again = asyncio.run(mend(HeardFault(call, "causal_world_model", 0.0, 0.0), proposals=10, seconds=60))
    assert again["status"] == goals.STALLED, again
    said = goals.load(done["slug"]).said
    assert len([entry for entry in said if "which governs her" in entry["words"]]) == 1, said


def test_a_none_her_function_was_handed_is_mended_by_the_checker_its_exception_asks_for(her_source):
    """AttributeError on None: her templates had no checker, so a fault of this, the commonest kind, had no mend."""
    import planted_pkg.people as people

    done = asyncio.run(mend(_fault(lambda: people.label(None)), proposals=80, seconds=900))
    assert done["status"] == "merged" and done["origin"] == "template:guard_none_value", done
    assert people.label(None) is None, "the running process runs the guarded body"
    assert "if person is not None else None" in (her_source / "planted_pkg" / "people.py").read_text()


def test_a_stalled_fault_taken_up_again_runs_on_her_source_as_it_now_is(her_source):
    """LIVE 16 November 2026: her drill's retry ran in the workspace of the try before, on the old source, so a guard
    fixed in between still failed there."""
    import planted_pkg.alone as alone

    first = asyncio.run(mend(_fault(lambda: alone.half(4)), proposals=40, seconds=600))
    assert first["status"] == goals.STALLED
    (her_source / "NOTES.md").write_text("moved on\n")
    _git("-c", "user.name=t", "-c", "user.email=t@t", "add", "-A", cwd=her_source)
    _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "moved", cwd=her_source)
    asyncio.run(mend(_fault(lambda: alone.half(4)), proposals=40, seconds=600))
    workspace = goals.load(first["slug"]).workspace
    assert _git("rev-parse", "HEAD", cwd=workspace).strip() == _git("rev-parse", "HEAD", cwd=her_source).strip()


def test_her_mend_outlives_a_bound_put_on_the_cycle_that_started_it(monkeypatch):
    """LIVE 16 November 2026: her repair executor ran the cycle under a 90 s bound, which cancelled her drill's mend
    after its gates passed and it landed on origin, so it was never loaded into her running process."""
    from types import SimpleNamespace

    from core.agency import mending_a_fault_of_hers
    from core.self_modification.self_modification_engine import (
        AutonomousSelfModificationEngine as Engine,
    )

    finished = []

    async def a_slow_mend(**_kwargs):
        await asyncio.sleep(0.3)
        finished.append("mended")
        return []

    monkeypatch.setattr(mending_a_fault_of_hers, "mend_the_faults_she_heard", a_slow_mend)
    engine = SimpleNamespace()

    async def run():
        async def the_cycle():
            assert Engine._start_mending(engine) is True
            assert Engine._start_mending(engine) is False, "one mend at a time"
            await asyncio.sleep(10)

        with pytest.raises(TimeoutError):
            await asyncio.wait_for(the_cycle(), timeout=0.05)
        await engine._mending

    asyncio.run(run())
    assert finished == ["mended"]


def test_a_fault_no_template_reaches_is_mended_from_the_values_her_runs_had(her_source):
    """ValueError from blank text: no checker answers it and no template at its lines stops it. Semantic repair finds
    the condition from what her runs had at the return: digits was '' where the test failed and '12' where it passed."""
    import planted_pkg.counts as counts

    done = asyncio.run(mend(_fault(lambda: counts.count_in("  ")), proposals=200, seconds=900))
    assert done["status"] == "merged" and done["origin"].startswith("semantic"), done
    assert counts.count_in("  ") is None and counts.count_in(" 12 ") == 12, "the running process runs the mend"


def test_a_fault_in_a_method_is_mended_on_its_rebuilt_instance_and_loaded(her_source):
    """A method raised on an instance of hers: its test rebuilds the instance from its state (test carving), the mend
    is found there, and an instance made before the mend runs the mended method."""
    import planted_pkg.basket as basket

    held = basket.Basket([1, 2])
    done = asyncio.run(mend(_fault(held.first), proposals=120, seconds=900))
    assert done["status"] == "merged", done
    assert done["loaded"]["functions"] == ["Basket.first"], done["loaded"]
    assert held.first() == 1
    with pytest.raises(ValueError, match="empty"):
        basket.Basket([]).first()


def test_a_draft_her_gates_refused_is_asked_again_on_her_source_as_it_now_is(her_source, monkeypatch):
    """LIVE 17 November 2026, 04:16 to 04:17: her drill's mend passed every gate but governance-lint, which main had
    failed for a reason outside her draft; taken up again, her loop made the fault again over her own draft, the draft
    mended it, and she was told "its test did not raise what she raised"."""
    import planted_pkg.rows as rows

    gates = {"governance-lint": {"passed": False, "tail": "NEW raw_file_mutation | somewhere else"}}
    monkeypatch.setattr(goals, "the_gates_her_yes_asks", lambda record: dict(gates))
    first = asyncio.run(mend(_fault(lambda: rows.first([1, 2])), proposals=80, seconds=900))
    assert first["status"] == goals.WORKING and goals.load(first["slug"]).status == goals.WORKING, first
    (her_source / "NOTES.md").write_text("the red mended elsewhere\n")
    _git("-c", "user.name=t", "-c", "user.email=t@t", "add", "-A", cwd=her_source)
    _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "moved", cwd=her_source)
    gates["governance-lint"]["passed"] = True

    again = asyncio.run(mend(_fault(lambda: rows.first([1, 2])), proposals=80, seconds=900))
    assert again["status"] == "merged" and again["why"] == "her draft asked of her gates again", again
    assert again["loaded"] == {"functions": ["first"], "waits": [], "commit": goals.source_head()}
    assert rows.first([1, 2]) == 1
    assert _git("log", "--format=%s", "-1", cwd=her_source).startswith("Mend planted_pkg.rows.first")
    assert any("asked my gates again" in said["words"] for said in goals.load(first["slug"]).said)


def test_her_mend_starts_with_nobody_yet_spoken_to_her(monkeypatch):
    """LIVE 26 November 2026: after a restart her mending waited on "no_user_anchor", the policy for background work
    before anybody has spoken to her, with nine faults and a draft ready to land and nobody there. Her mend asks her
    Python and her tests, not her model, and nobody need speak first."""
    from types import SimpleNamespace

    from core.self_modification import self_modification_engine as module
    from core.self_modification.self_modification_engine import AutonomousSelfModificationEngine as Engine

    asked: list[dict] = []

    def policy(_orchestrator=None, **given):
        asked.append(given)
        return "" if given.get("allow_no_user_anchor") else "no_user_anchor"

    started: list[bool] = []
    engine = SimpleNamespace(monitoring_enabled=True, monitor_interval=0.01, _repair_event=asyncio.Event())

    def start_mending() -> bool:
        started.append(True)
        engine.monitoring_enabled = False
        return True
    engine._start_mending = start_mending
    from core.runtime import background_policy

    monkeypatch.setattr(background_policy, "background_activity_reason", policy)
    monkeypatch.setattr(module, "resolve_orchestrator", lambda: None)
    asyncio.run(asyncio.wait_for(Engine._monitoring_loop(engine), timeout=5))
    assert started == [True] and asked[0]["allow_no_user_anchor"] is True and asked[0]["needs_the_model"] is False


def test_conflicted_mend_does_not_ask_gates_on_the_stale_draft(her_source, monkeypatch):
    import planted_pkg.rows as rows

    checked = []

    def ask(record):
        checked.append(record.base)
        return {"lint": {"passed": False, "tail": "unrelated lint failure"}}

    monkeypatch.setattr(goals, "the_gates_her_yes_asks", ask)
    fault = _fault(lambda: rows.first([1, 2]))
    first = asyncio.run(mend(fault, proposals=80, seconds=900))
    old = goals.load(first["slug"])
    assert old.status == goals.WORKING
    assert checked == [old.base]

    changed = her_source / "planted_pkg" / "rows.py"
    changed.write_text(_ROWS.replace("if len(rows) > 0:", "if not rows:"))
    _git("add", "--", str(changed), cwd=her_source)
    _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "restore row access", cwd=her_source)
    current = goals.source_head()

    again = asyncio.run(mend(fault, proposals=80, seconds=900))
    stopped = goals.load(first["slug"])
    assert again["status"] == stopped.status == goals.STALLED
    assert checked == [old.base]
    assert stopped.stalled_on == current
    assert stopped.offer["commit"] == old.offer["commit"]
    assert _git("rev-parse", "HEAD", cwd=stopped.workspace).strip() == old.offer["commit"]
    assert any("workspace could not be brought up" in item["words"] for item in stopped.said)


def _committed(source, said):
    _git("-c", "user.name=t", "-c", "user.email=t@t", "add", "-A", cwd=source)
    _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", said, cwd=source)
    return goals.source_head()


def test_a_fault_mended_elsewhere_ends_its_goal_and_sets_her_draft_aside(her_source, monkeypatch):
    """LIVE 3 to 18 December 2026: a config attribute was put right in her source, and her own draft for it, which a
    test of hers refused, was carried onto each commit after and asked of her gates again."""
    import planted_pkg.rows as rows

    asked = []

    def ask(record):
        asked.append(record.base)
        return {"tests": {"passed": False, "finished": True, "tail": "a test of hers says otherwise"}}

    monkeypatch.setattr(goals, "the_gates_her_yes_asks", ask)
    fault = replace(_fault(lambda: rows.first([1, 2])), source=goals.source_head())
    first = asyncio.run(mend(fault, proposals=80, seconds=900))
    drafted = goals.load(first["slug"])
    assert drafted.offer["commit"] and len(asked) == 1
    (her_source / "planted_pkg" / "rows.py").write_text(_ROWS + "\n\ndef last(rows):\n    return rows[-1]\n")
    _committed(her_source, "something else in the same file")
    asyncio.run(mend(fault, proposals=80, seconds=900))
    assert len(asked) == 2, "the fault is still made without her draft, so her draft is still asked"

    (her_source / "planted_pkg" / "rows.py").write_text(_ROWS.replace("if len(rows) > 0:", "if not rows:"))
    now = _committed(her_source, "mended by somebody else")
    ended = asyncio.run(mend(fault, proposals=80, seconds=900))
    record = goals.load(first["slug"])
    assert ended["status"] == record.status == goals.DONE and len(asked) == 2, ended
    assert record.came_of_it["made_on"] == fault.source and record.came_of_it["not_made_on"] == now
    assert not record.offer and record.offers_before[-1]["commit"], "her draft is kept as one she tried"
    assert _git("rev-parse", "HEAD", cwd=record.workspace).strip() == record.base, "back where her draft began"
    assert len(_git("worktree", "list", cwd=her_source).splitlines()) == 2, "each source tried on is taken away again"

    again = asyncio.run(mend(fault, proposals=80, seconds=900))
    assert again["why"] == record.came_of_it["words"] and goals.load(first["slug"]).said == record.said


def test_a_fault_raised_again_after_its_goal_ended_is_hers_to_work_again(her_source):
    import planted_pkg.rows as rows

    fault = replace(_fault(lambda: rows.first([1, 2])), source=goals.source_head())
    slug = goals.slug_of(goal_for(fault))
    goals._write_now(goals.GoalRecord(goal=goal_for(fault), slug=slug, status=goals.DONE,
                                      came_of_it={"words": "It is mended.", "at": 100.0}))
    assert asyncio.run(mend(replace(fault, last_at=99.0), proposals=80, seconds=900))["status"] == goals.DONE
    assert asyncio.run(mend(replace(fault, last_at=101.0), proposals=80, seconds=900))["status"] == "merged"


def test_a_fault_her_test_makes_on_neither_source_is_not_called_mended(her_source):
    import planted_pkg.rows as rows

    heard_on = goals.source_head()
    fault = _fault(lambda: rows.first([1, 2]))
    never = replace(fault, source=heard_on, call=replace(fault.call, error_type="builtins.TimeoutError"))
    (her_source / "NOTES.md").write_text("moved\n")
    _committed(her_source, "moved")
    stopped = asyncio.run(mend(never, proposals=80, seconds=900))
    assert stopped["status"] == goals.STALLED and stopped["why"] == "its test did not raise what she raised"


def test_a_fault_kept_without_its_source_is_tried_on_the_last_commit_before_it(her_source):
    import planted_pkg.rows as rows

    before = goals.source_head()
    made_at = float(_git("log", "-1", "--format=%ct", cwd=her_source))
    (her_source / "NOTES.md").write_text("moved\n")
    _git("add", "-A", cwd=her_source)
    dated = {"GIT_COMMITTER_DATE": f"{int(made_at) + 60} +0000", "GIT_AUTHOR_DATE": f"{int(made_at) + 60} +0000"}
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "later"], cwd=her_source,
                   check=True, env={**os.environ, **dated})
    fault = _fault(lambda: rows.first([1, 2]))
    assert _the_source_it_was_heard_on(replace(fault, first_at=made_at + 30)) == before
    assert _the_source_it_was_heard_on(replace(fault, first_at=made_at + 90)) == goals.source_head()
    assert _the_source_it_was_heard_on(replace(fault, source="abc")) == "abc"


def test_a_fault_heard_on_a_later_source_keeps_the_call_made_there(monkeypatch):
    heard = faults_she_can_reproduce
    call = a_call_that_failed.FailedCall(module="core.notes", qualname="count", file="core/notes.py", line=3,
                                         error_type="builtins.ValueError", error_message="no", positional=("1",))
    record = SimpleNamespace(severity="warning", failed_call=call, timestamp=1.0, subsystem="planted")
    heard.forget_for_test()
    try:
        monkeypatch.setattr(heard, "_undo_a_mend_that_did_not_hold", lambda record: None)
        for source, positional, at in (("old", ("1",), 1.0), ("old", ("2",), 2.0), ("new", ("3",), 3.0)):
            monkeypatch.setattr(heard, "_BEGAN_ON", [source])
            heard.hear(SimpleNamespace(**{**vars(record), "failed_call": replace(call, positional=positional),
                                          "timestamp": at}))
        (kept,) = heard.faults_heard()
        assert (kept.call.positional, kept.source, kept.times, kept.first_at, kept.last_at) == (("3",), "new", 3, 1.0, 3.0)
        assert heard._from_row(json.loads(json.dumps(heard._as_row(kept)))) == kept
        assert heard._FIRST_HEARD[0] == 2, "what is kept on disk is written again when the call kept changes"
    finally:
        heard.forget_for_test()
