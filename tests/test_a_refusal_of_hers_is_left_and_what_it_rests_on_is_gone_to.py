"""A function that made its own error is left as it is, and what that rests on is gone to, with no model asked (F15).

LIVE 26 and 27 November 2026 two drafts of hers waited to land, each held back only by a gate that failed for reasons
of its own. One added ``and not coerced`` after a check that already holds, so ``_coerce_argv`` could never refuse an
empty word; the call that failed had passed an empty subtitle to a notification. The other dropped the report of an
unhealthy subsystem from ``DistributedResilienceCore._request_recovery``, on a host refusing a worker for want of memory.
Each function had done what it was written to do.

Her model was asked which of them that was so of, until 30 November 2026. Of the 12 it had read, its answer and its own
words agreed on 3, and eleven mends were stopped by what it said. Bryan: "The point is for the system to be the authority
and direction. Not the model".
"""
from __future__ import annotations

import ast
import asyncio
import inspect
import json
from types import SimpleNamespace

import pytest

from core.agency import her_goal_at_work as goals
from core.agency import mending_a_fault_of_hers as mending
from core.runtime.a_call_that_failed import FailedCall
from core.self_modification import a_mend_her_model_proposes as last_resort
from core.self_modification import faults_she_can_reproduce as heard
from core.self_modification import her_real_calls as real_calls
from core.self_modification import repair_by_selection
from core.self_modification import what_a_refusal_rests_on as rests
from core.self_modification import where_a_fault_lies as lies
from core.self_modification.fix_templates import changes_at
from tests.test_her_goal_is_worked_by_her import _git, her_source  # noqa: F401

pytestmark = pytest.mark.unit

REFUSES = '''def coerce(argv):
    if not argv:
        raise ValueError("argv must not be empty")
    coerced = [str(part) for part in argv]
    if any(not part for part in coerced):
        raise ValueError("argv entries must not be empty")
    return coerced
'''

REPORTS = '''class SubsystemDown(RuntimeError):
    pass


class Resilience:
    def request(self, name, method):
        if method is None:
            record_degradation(
                SubsystemDown(f"subsystem {name} is unhealthy"),
                severity="warning",
            )
            self.pending = name
        return None
'''

CRASHES = '''def first(items, key):
    value = items[key]
    return value
'''


def _call(qualname: str, line: int, error: str, message: str, **keywords: str) -> FailedCall:
    return FailedCall(module="core.notes", qualname=qualname, file="core/notes.py", line=line, error_type=error,
                      error_message=message, keywords=tuple(keywords.items()))


ARGV = _call("coerce", 6, "builtins.ValueError", "argv entries must not be empty",
             argv="['osascript', '-e', 'display notification', 'Stretch break', '', 'Tink']")
DOWN = _call("Resilience.request", 9, "core.notes.SubsystemDown", "subsystem orchestrator is unhealthy",
             name="'orchestrator'", method="None")


def _heard(call: FailedCall) -> heard.HeardFault:
    return heard.HeardFault(call, "notes", 0.0, 0.0)


def _her_source_is(her_source, text: str) -> None:
    (her_source / "core" / "notes.py").write_text(text)
    _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "as it is now", cwd=her_source)


@pytest.fixture
def no_change(monkeypatch):
    """Nothing is searched for, and nothing is looked up."""
    async def never(*_how, **_more):
        raise AssertionError("a change was searched for, or something was looked up")

    monkeypatch.setattr(repair_by_selection, "repair_by_selection", never)
    monkeypatch.setattr(mending, "_what_her_sources_say", never)


def _made_again(monkeypatch, output: str, *, reproduced: bool = True) -> list[FailedCall]:
    made: list[FailedCall] = []

    async def reproduce(fault, _workspace):
        made.append(fault.call)
        return heard.Reproduction(
            fault, "tests/her_faults/test_fault.py", reproduced, output,
            heard.raised_again_at(fault.call, output),
        )

    monkeypatch.setattr(heard, "reproduce", reproduce)
    return made


# ── which it was ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("source", "line", "error", "raised"), [
    (REFUSES, 6, "builtins.ValueError", True),
    (REPORTS, 9, "core.notes.SubsystemDown", True),
    (REPORTS, 8, "core.notes.SubsystemDown", True),
    (CRASHES, 2, "builtins.KeyError", False),
    ("def again():\n    try:\n        go()\n    except OSError:\n        raise\n", 5, "builtins.OSError", False),
])
def test_her_python_finds_whether_the_function_raised_it_itself(source, line, error, raised):
    assert lies.raised_here(source, line, error) is raised


def _refuses_at(source, message, line=1, *, error="ValueError", name="f"):
    return lies.refuses_at(source, name, error, line=line, message=message)


@pytest.mark.parametrize(("call", "said"), [
    ('ValueError("no " "room")', "no room"),
    ('ValueError(f"{a} of {b} left")', "3 of 4 left"),
    ('ValueError("only " + str(a) + " left")', "only 3 left"),
    ('errors.ValueError("no room")', "no room"),
    ('ValueError(f"{a}: x" + why)', "3: x and more\nthan one line"),
])
def test_a_refusal_is_found_by_its_words_wherever_its_line_is_now(call, said):
    source = f"def f(a, b, why):\n    if a:\n        pass\n    if b:\n        raise {call}\n"
    for heard_at in (1, 5, 900):
        assert _refuses_at(source, said, heard_at) == 5
        assert _refuses_at(source, "something else", heard_at) is None, "another error of its kind, whatever line it is at"
        assert _refuses_at(source, said, heard_at, error="KeyError") is None
    assert _refuses_at(source, said, name="g") is None and _refuses_at("def f(:\n", said) is None


def test_one_whose_words_are_filled_in_as_it_runs_is_it_only_where_it_was_heard_from():
    for call in ("ValueError(why)", "ValueError()", 'ValueError("a", "b")', 'ValueError("a", code=3)', "ValueError"):
        source = f"def f(why):\n    if why:\n        raise {call}\n"
        assert _refuses_at(source, "anything", 3) == 3 and _refuses_at(source, "anything", 2) is None
        assert lies.refuses_at(source, "f", "ValueError", line=90, message=None) == 3, "or where any that it builds is meant"


def test_the_nearest_is_taken_of_two_that_say_the_same():
    source = 'def f(a, b):\n    if a:\n        raise ValueError("no")\n    if b:\n        raise ValueError("no")\n'
    assert [_refuses_at(source, "no", line) for line in (1, 3, 5, 9)] == [3, 3, 5, 5]


def test_one_made_by_a_function_it_defines_is_not_its_own():
    source = 'def f(a):\n    def g():\n        raise ValueError("no")\n    return g\n'
    assert _refuses_at(source, "no", 3) is None and _refuses_at(source, "no", 1, name="f.g") == 3


def test_words_cut_short_where_they_are_kept_are_still_found():
    long = "x" * 700
    for call, said in (('f"too long: {a}"', f"too long: {long}"), ('f"{a} is too long"', f"{long} is too long"),
                       (f'"{long}"', long)):
        source = f"def f(a):\n    raise ValueError({call})\n"
        cut = said[:lies.WORDS_KEPT]
        assert (_refuses_at(source, cut, 9) == 2) is (call != 'f"{a} is too long"'), "none of its words were kept"
        assert _refuses_at(source, "other words " + cut[:-20], 9) is None
    source = 'def f(a, b):\n    raise ValueError(f"of {a} there were too many to keep")\n'
    whole = "of " + "y" * (lies.WORDS_KEPT - 20) + " there were too many to keep"
    assert _refuses_at(source, whole[:lies.WORDS_KEPT], 9) == 2, "cut in the middle of its own words"


def test_a_report_of_a_fault_is_never_a_statement_to_drop():
    dropped = [changed for name, changed in changes_at(REPORTS, 8) if name == "drop_statement"]
    assert not dropped, "the report of an unhealthy subsystem is what the function found"
    plain = REPORTS.replace("SubsystemDown(f\"subsystem {name} is unhealthy\")", "name")
    assert [name for name, _ in changes_at(plain, 8) if name == "drop_statement"], "a call that reports nothing may go"


# ── what is done ────────────────────────────────────────────────────────────


@pytest.fixture
def hers_come_back(monkeypatch):
    """Calls of hers have come back from any function, as it is now."""
    monkeypatch.setattr(real_calls, "her_real_calls", lambda: SimpleNamespace(came_back=lambda *_of: 745220))


@pytest.mark.parametrize("above", ["", "import os\n\n\ndef other():\n    return os.name\n\n\n"], ids=["where-it-was-heard", "moved-since"])
def test_a_refusal_is_left_with_what_it_rests_on_and_no_change_is_searched_for(  # noqa: F811
        her_source, monkeypatch, no_change, hers_come_back, above):  # noqa: F811
    _her_source_is(her_source, above + REFUSES)
    made = _made_again(monkeypatch, "")
    done = asyncio.run(mending.mend(_heard(ARGV), proposals=4, seconds=30.0))
    record = goals.load(done["slug"])
    assert not made, "it is not made again"
    assert record.status == goals.STALLED and record.last_check["by_design"]
    assert "It rests on what it was called with (argv)" in record.last_check["why"]
    assert "745220 of my calls have come back from it as it is now" in record.last_check["why"]
    assert json.loads(record.last_check["evidence"])["given"] == ["argv"]


def test_a_report_is_left_before_any_test_is_written(her_source, monkeypatch, no_change):  # noqa: F811
    """A watchdog's report of a lag says what happened on the machine then; no test makes it again."""
    _her_source_is(her_source, REPORTS)
    made = _made_again(monkeypatch, "")
    done = asyncio.run(mending.mend(_heard(DOWN), proposals=4, seconds=30.0))
    assert not made and "what it was called with (method)" in goals.load(done["slug"]).last_check["why"]


TWO = '''def pick(items, key, why):
    if why:
        raise KeyError(why)
    return items[key]
'''
PICK = _call("pick", 12, "builtins.KeyError", "'k'", items="{}", key="'k'", why="''")


def _raised_at(line: int) -> str:
    return f"tests/her_faults/test_fault.py:20: in test_fault\ncore/notes.py:{line}: in pick\nE   KeyError: 'k'\n"


def test_one_whose_words_cannot_say_is_told_by_the_line_it_is_raised_at_when_it_is_made_again(  # noqa: F811
        her_source, monkeypatch, hers_come_back):  # noqa: F811
    _her_source_is(her_source, TWO)
    monkeypatch.setattr(mending, "_what_her_sources_say", lambda *_how: asyncio.sleep(0))
    searched: list[tuple[str, int]] = []
    monkeypatch.setattr(mending, "her_own_python_first", lambda _workspace, at, then, *_how, **_more: searched.append((at, then)))

    async def selection(_defect, **_how):
        return SimpleNamespace(best=None, stopped="nothing mended it", to_json=dict)

    monkeypatch.setattr(repair_by_selection, "repair_by_selection", selection)
    _made_again(monkeypatch, _raised_at(3))
    done = asyncio.run(mending.mend(_heard(PICK), proposals=4, seconds=30.0))
    assert not searched and goals.load(done["slug"]).last_check["by_design"], "it was the refusal, so it is left"

    _made_again(monkeypatch, _raised_at(4))
    done = asyncio.run(mending.mend(_heard(PICK), proposals=4, seconds=30.0, model=lambda *at: ("asked of", at)))
    assert searched == [(("core/notes.py", 4), ("asked of", ("core/notes.py", 4)))], "it is searched for where it is now"
    assert not goals.load(done["slug"]).last_check["by_design"]


def test_one_only_recorded_when_it_is_made_again_is_taken_for_a_report_where_the_function_could_have_made_it(
        her_source, monkeypatch, no_change):  # noqa: F811
    _her_source_is(her_source, REPORTS.replace('f"subsystem {name} is unhealthy"', "name"))
    monkeypatch.setattr(mending, "_what_her_sources_say", lambda *_how: asyncio.sleep(0))
    _made_again(monkeypatch, "AssertionError: it recorded SubsystemDown again")
    moved = _call("Resilience.request", 40, "core.notes.SubsystemDown", "orchestrator", name="'orchestrator'", method="None")
    done = asyncio.run(mending.mend(_heard(moved), proposals=4, seconds=30.0))
    assert goals.load(done["slug"]).last_check["by_design"]


def _waiting_draft(her_source, monkeypatch, source, call):  # noqa: F811
    _her_source_is(her_source, source)
    fault = _heard(call)
    record = goals.GoalRecord(goal=mending.goal_for(fault), slug=goals.slug_of(mending.goal_for(fault)))
    workspace = goals.ensure_workspace(record)
    (workspace / "core" / "notes.py").write_text(source + "\n\nDRAFTED = True\n")
    _git("commit", "-qam", "her draft", cwd=workspace)
    record.status = goals.OFFERED
    record.offer = {"commit": _git("rev-parse", "HEAD", cwd=workspace), "files": ["core/notes.py"], "at": 1.0}
    asyncio.run(goals.save(record))
    taken: list[str] = []
    monkeypatch.setattr(heard, "faults_heard", lambda: [fault])
    monkeypatch.setattr(goals, "source_head", lambda: "head-a")
    monkeypatch.setattr(goals, "brought_up", lambda record, head: f"{record.slug}-on-{head}")
    # What her own yes returns when it lands a draft: the commit it landed (her_goal_at_work.approve).
    monkeypatch.setattr(goals, "take_it_herself", lambda slug: taken.append(slug) or {"ok": True, "commit": "d" * 40})
    return record, taken


def test_a_waiting_draft_not_shown_to_keep_what_it_refuses_is_set_aside_and_not_taken(her_source, monkeypatch):  # noqa: F811
    record, taken = _waiting_draft(her_source, monkeypatch, REFUSES, ARGV)
    done = asyncio.run(mending._ask_again_of_a_draft_that_waits())
    after = goals.load(record.slug)
    assert not taken, "her own yes is not asked to take it"
    assert after.status == goals.STALLED and after.last_check["by_design"] and "argv" in done["why"]
    assert "the draft was not shown to keep what it refuses" in done["why"]
    assert not after.offer.get("commit") and after.offers_before[-1]["set_aside"]


@pytest.mark.parametrize("since", [0, 3])
def test_one_shown_to_keep_it_stands_until_a_call_of_hers_gets_past_the_check(her_source, monkeypatch, since):  # noqa: F811
    record, taken = _waiting_draft(her_source, monkeypatch, REFUSES, ARGV)
    record.offer["kept_refusing"] = True
    asyncio.run(goals.save(record))
    monkeypatch.setattr(real_calls, "her_real_calls", lambda: SimpleNamespace(came_back=lambda *_of: since))
    asyncio.run(mending._ask_again_of_a_draft_that_waits())
    assert taken == ([] if since else [record.slug])


def test_a_waiting_draft_that_mends_a_crash_goes_on_to_her_gates(her_source, monkeypatch):  # noqa: F811
    crash = _call("first", 2, "builtins.KeyError", "'k'", items="{}", key="'k'")
    record, taken = _waiting_draft(her_source, monkeypatch, CRASHES, crash)
    asyncio.run(mending._ask_again_of_a_draft_that_waits())
    assert taken == [record.slug]


def test_a_waiting_drafts_fault_is_found_in_her_state_before_this_run_has_heard_it(her_source, monkeypatch, tmp_path):  # noqa: F811
    """LIVE 27 November 2026 her first step at a start asked a waiting draft again before the faults of her last run
    were heard again, and its fault was not found."""
    kept = tmp_path / "heard.json"
    fault = heard.HeardFault(ARGV, "notes", 1.0, 2.0)
    kept.write_text(json.dumps([heard._as_row(fault)]))
    monkeypatch.setattr(heard, "faults_heard", lambda: [])
    monkeypatch.setattr(heard, "where_heard_faults_are_kept", lambda: kept)
    record = goals.GoalRecord(goal=mending.goal_for(fault), slug=goals.slug_of(mending.goal_for(fault)))
    assert mending._the_fault_of(record) == fault


def test_the_line_it_was_raised_at_is_the_functions_own_and_the_innermost():
    output = ("tests/her_faults/test_fault.py:3: in test_fault\ncore/notes.py:7: in pick\ncore/other.py:9: in pick\n"
              "core/notes.py:8: in pick_one\ncore/notes.py:11: in pick\ncore/notes.py:30: in inner\nE   KeyError")
    assert heard.raised_again_at(PICK, output) == 11
    assert heard.raised_again_at(PICK, "AssertionError: it recorded KeyError again") is None


# ── nothing of it is a model's ──────────────────────────────────────────────


@pytest.mark.parametrize("module", [lies, rests])
def test_where_a_fault_lies_and_what_it_rests_on_use_nothing_that_could_ask_a_model(module):
    """They read code, and only with Python itself and each other."""
    used = {name.name for node in ast.walk(ast.parse(inspect.getsource(module))) if isinstance(node, ast.Import) for name in node.names}
    used |= {node.module for node in ast.walk(ast.parse(inspect.getsource(module))) if isinstance(node, ast.ImportFrom)}
    assert {name for name in used if name.startswith(("core", "interface"))} <= {"core.self_modification.where_a_fault_lies"}
    assert not {name for name in used if name.partition(".")[0] in {"asyncio", "httpx", "requests", "urllib", "subprocess", "pydantic"}}


def test_her_model_is_asked_only_for_a_candidate_and_the_tests_decide(her_source, monkeypatch):  # noqa: F811
    """Every use of her model in the loop is the search's last proposer, and it is not asked while a fault is being placed."""
    source = inspect.getsource(mending)
    named = {node.attr if isinstance(node, ast.Attribute) else node.id for node in ast.walk(ast.parse(source))
             if isinstance(node, (ast.Attribute, ast.Name)) and "model" in (node.attr if isinstance(node, ast.Attribute) else node.id)}
    assert named == {"model", "her_model_as_a_last_resort"}

    _her_source_is(her_source, REPORTS)
    _made_again(monkeypatch, "")

    def asked(*_at):
        raise AssertionError("her model was made ready for a refusal")

    done = asyncio.run(mending.mend(_heard(DOWN), proposals=4, seconds=30.0, model=asked))
    assert goals.load(done["slug"]).last_check["by_design"]
    assert list(inspect.signature(last_resort.her_model_as_a_last_resort).parameters)[:2] == ["path", "line"]
