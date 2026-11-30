"""A check is changed only where nothing is known to get past it, and whatever changes it, it still refuses (F15).

LIVE 26 November 2026 her loop added ``and not coerced`` to a check, after which it could never refuse. The fault's test
passed, the statement that refuses was still there, and the draft was held back only by a gate that failed for another
reason. Here each change is tried as she would try it, and so is one her model offers.
"""
from __future__ import annotations

import ast
import asyncio
import dataclasses
import importlib
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.agency import mending_a_fault_of_hers as mending
from core.runtime import a_call_that_failed
from core.runtime.a_call_that_failed import FailedCall, the_call_that_failed
from core.self_modification import faults_she_can_reproduce as heard
from core.self_modification import her_real_calls as real
from core.self_modification import loop_drill
from core.self_modification.repair_by_selection import (
    Defect,
    Edit,
    repair_by_selection,
)
from core.self_modification.what_a_refusal_rests_on import RestsOn, what_it_rests_on
from tests.test_her_loop_mends_a_fault_of_her_own_running import (  # noqa: F401
    _fault,
    her_source,
)

pytestmark = pytest.mark.unit

CHECK = "    if len(rows) > 0:\n"
CHANGES = {
    "what it refuses is taken away": ('        raise ValueError("there are no rows")\n', "        pass\n"),
    "what it says is reworded": ('"there are no rows"', '"none"'),
    "it can never refuse": (CHECK, "    if len(rows) > 0 and not rows:\n"),
    "it would ask something outside": (CHECK, "    if len(rows) > len(open('rows').read()):\n"),
    "it is mended": (CHECK, "    if len(rows) == 0:\n"),
}


@pytest.mark.parametrize("whose", ["her own", "her model's"])
def test_only_a_change_that_keeps_refusing_is_a_mend_whoever_offers_it(her_source, monkeypatch, whose):  # noqa: F811
    import planted_pkg.rows as rows

    seen: list = []
    offered = [(name, (Edit("planted_pkg/rows.py", *change),)) for name, change in CHANGES.items()]

    async def proposes(_defect, _start, parent, _n):
        return [] if parent is not None or seen else seen.extend(offered) or offered

    def first(_workspace, _at, then=None, *_how, **_more):
        return proposes if whose == "her own" else then

    real_search, lineages = repair_by_selection, []

    async def search(*how, **more):
        lineages.append(await real_search(*how, **more))
        return lineages[-1]

    monkeypatch.setattr(mending, "her_own_python_first", first)
    monkeypatch.setattr("core.self_modification.repair_by_selection.repair_by_selection", search)
    done = asyncio.run(mending.mend(_fault(lambda: rows.first([1, 2])), proposals=20, seconds=900,
                                    model=(lambda _file, _line: proposes) if whose == "her model's" else None))
    assert done["status"] == "merged" and done["origin"] == "it is mended", done
    tried = {one.origin: one for one in lineages[0].candidates}
    assert "takes away" in tried["what it refuses is taken away"].refused
    assert "rewords" in tried["what it says is reworded"].refused
    assert "could not be tried" in tried["it would ask something outside"].refused
    dead = tried["it can never refuse"]
    assert not dead.refused and dead.fitness.fixed == 1 and dead.fitness.broken == 1 and not dead.fitness.mends
    with pytest.raises(ValueError, match="no rows"):
        rows.first([])
    assert not list((her_source / "tests").rglob("test_still_refuses_*")), "the test of it is hers to search with, and is not kept"


def test_a_change_that_is_not_one_to_try_is_not_run():
    ran: list[dict] = []

    async def run(tests, sources):
        ran.append(dict(sources))
        return dict.fromkeys(tests, sources["a.py"] == "two\n"), ""

    async def propose(_defect, _start, parent, _n):
        return [] if parent or ran[1:] else [("no", (Edit("a.py", "one", "bad"),)), ("yes", (Edit("a.py", "one", "two"),))]

    async def keeps(changed):
        return "it is bad" if "bad" in changed["a.py"] else ""

    lineage = asyncio.run(repair_by_selection(Defect(("t",), ("a.py",), "failed"), sources={"a.py": "one\n"}, neighbours=["g"], run=run,
                                              propose=propose, proposals=4, deadline=float("inf"), keeps=keeps))
    assert [one.refused for one in lineage.candidates] == ["it is bad", ""] and not any("bad" in one["a.py"] for one in ran)


# ── whether the check may be wrong ──────────────────────────────────────────


RESTS = RestsOn(("rows",), (), (), "digest", made_at=(4, 4), checked_at=(3,), only_works_out_before=True)


@pytest.mark.parametrize(("change", "could"), [
    ({}, True),
    ({"given": (), "held": ("self.rows",)}, True),
    ({"a_report": True}, False),
    ({"used": ("ask",)}, False),
    ({"given": ()}, False),
    ({"checked_at": ()}, False),
    ({"checked_at": (3, 4)}, False),
    ({"only_works_out_before": False}, False),
])
def test_what_her_code_can_rule_out(change, could):
    assert dataclasses.replace(RESTS, **change).could_be_the_check is could


@pytest.mark.parametrize(("before", "only"), [
    ("kept = [one.strip() for one in rows]", True),
    ("kept = {}\n    kept['a'] = len(rows)\n    kept.update(b=1)", True),
    ("say(rows)", False),
    ("rows.unlink()", False),
    ("open(rows)", False),
    ("del rows[0]", False),
    ("with held(rows):\n        pass", False),
    ("import other", False),
    ("global KEPT\n    KEPT = rows", False),
])
def test_all_that_can_run_before_it_only_works_things_out(before, only):
    source = f"def f(rows):\n    {before}\n    if not rows:\n        raise ValueError('no')\n    say(rows)\n"
    line = next(n for n, text in enumerate(source.splitlines(), 1) if "raise" in text)
    assert what_it_rests_on(source, "f", line, "ValueError").only_works_out_before is only
    waits = what_it_rests_on("async " + source, "f", line, "ValueError")
    assert not waits.only_works_out_before
    watched = what_it_rests_on("@watched\n" + source, "f", line + 1, "ValueError")
    assert not watched.only_works_out_before
    # Between the check and what it makes counts too, since a try runs as far as that.
    between = "def f(rows):\n    if not rows:\n        say(rows)\n        raise ValueError('no')\n"
    assert not what_it_rests_on(between, "f", 4, "ValueError").only_works_out_before


CALL = FailedCall(module="core.notes", qualname="first", file="core/notes.py", line=4, error_type="builtins.ValueError", error_message="no")


@pytest.mark.parametrize(("rests", "came_back", "tests", "said", "why"), [
    (dataclasses.replace(RESTS, a_report=True), 0, [], "", "it reports what it found"),
    (dataclasses.replace(RESTS, used=("ask",)), 0, [], "", "nothing in it shows"),
    (RESTS, 7, [], "", "7 of my calls have come back"),
    (RESTS, 0, ["t.py"], 'aura-what-got-past:{"past": "t.py::test_one"}', "as in t.py::test_one"),
    (RESTS, 0, ["t.py"], "", "could not be found"),
    (RESTS, 0, ["t.py"], OSError("no"), "could not be found"),
    (RESTS, 0, ["t.py"], 'aura-what-got-past:{"past": ""}', ""),
    (RESTS, 0, [], OSError("nothing is run"), ""),
])
def test_it_may_be_wrong_only_where_nothing_is_known_to_get_past_it(monkeypatch, tmp_path, rests, came_back, tests, said, why):
    from core.agency import her_goal_at_work as goals

    async def governed(argv, **_how):
        assert argv[-1] == "t.py"
        if isinstance(said, Exception):
            raise said
        return 0, said

    monkeypatch.setattr(real, "her_real_calls", lambda: SimpleNamespace(came_back=lambda *_of: came_back))
    monkeypatch.setattr(goals, "tests_that_touch", lambda _files, _where: tests)
    monkeypatch.setattr(mending, "_governed_run", governed)
    left = asyncio.run(mending._why_it_is_left(heard.HeardFault(CALL, "notes", 0.0, 0.0), rests, tmp_path, "source"))
    assert why in left and bool(left) is bool(why)


# ── her own calls that came back ────────────────────────────────────────────


@pytest.fixture
def watching():
    sample = real.HerRealCalls(kept=1, draw=lambda: 0.0)
    yield sample
    sample.stop()


NTH = ("core/self_modification/loop_drill.py", "nth")


def test_the_calls_that_came_back_are_counted_for_the_function_as_it_is(watching):
    source = Path(loop_drill.__file__).read_text(encoding="utf-8")
    watching.watch([("core.self_modification.loop_drill", "nth")])
    assert watching.came_back(*NTH, source) == 0
    with pytest.raises(TypeError):
        loop_drill.nth(5, 0)
    assert watching.came_back(*NTH, source) == 0, "one that ended by raising did not come back"
    watching.mark_kept(watching.changes())
    loop_drill.nth([1, 2, 3], 1)
    assert watching.came_back(*NTH, source) == 1 and watching.unkept_changes(), "that one has is kept"
    loop_drill.nth([1, 2, 3], 0)
    assert watching.came_back(*NTH, source) == 2
    assert watching.came_back(*NTH, "\n\n# moved down\n" + source) == 2, "the same function further down is the same"
    assert watching.came_back(*NTH, source.replace("def nth(", "def nth_one(")) == 0
    assert watching.came_back(*NTH, "def nth(rows, n):\n    return rows[n + 1]\n") == 0, "another version says nothing of this one"
    assert watching.came_back(*NTH, "def nth(") == 0 and watching.came_back("core/other.py", "nth", source) == 0


def test_what_came_back_is_kept_across_a_restart_for_the_same_version_and_not_for_another(watching):
    source = Path(loop_drill.__file__).read_text(encoding="utf-8")
    watching.watch([("core.self_modification.loop_drill", "nth")])
    loop_drill.nth([1, 2, 3], 1)
    kept = watching.corpus()
    watching.stop()

    after = real.HerRealCalls(kept=1, draw=lambda: 0.0)
    try:
        after.take_up(kept)
        after.watch([("core.self_modification.loop_drill", "nth")])
        assert after.came_back(*NTH, source) == 1
    finally:
        after.stop()
    for was in ({"mark": "another", "came_back": 900}, {"mark": 3, "came_back": 900}, {"mark": "x"}, "x", None):
        kept["functions"]["::".join(NTH)]["as_it_is"] = was
        changed = real.HerRealCalls(kept=1, draw=lambda: 0.0)
        try:
            changed.take_up(kept)
            changed.watch([("core.self_modification.loop_drill", "nth")])
            assert changed.came_back(*NTH, source) == 0
        finally:
            changed.stop()


def test_calls_are_counted_for_a_function_of_a_module_that_takes_its_annotations_as_they_are(tmp_path, monkeypatch):
    """What is compared with the code she runs is compiled as that was, and not with what the module comparing it imports
    from ``__future__``: an annotation inside a function is part of its code, and is different code under it."""
    source = "def keeps(n):\n    def inner(m: int) -> int:\n        return m\n    return inner(n)\n"
    (tmp_path / "as_they_are.py").write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "as_they_are", raising=False)
    module = importlib.import_module("as_they_are")
    assert real._mark_of(module.keeps.__code__) == real._mark_of(real._code_in(source, "keeps"))


# ── that it still refuses something ─────────────────────────────────────────


@pytest.fixture
def still_refuses(tmp_path, monkeypatch):
    """Whether the test of a check passes on a function as it is changed, with what the function did past its check."""
    (tmp_path / "tried_pkg").mkdir()
    (tmp_path / "tried_pkg" / "__init__.py").write_text("")
    monkeypatch.setattr(a_call_that_failed, "_ROOT", tmp_path.resolve())
    monkeypatch.syspath_prepend(str(tmp_path))

    def loaded(source):
        (tmp_path / "tried_pkg" / "checks.py").write_text(source)
        for name in ("tried_pkg.checks", "tried_pkg"):
            monkeypatch.delitem(sys.modules, name, raising=False)
        importlib.invalidate_caches()
        sys.dont_write_bytecode, before = True, sys.dont_write_bytecode
        try:
            return importlib.import_module("tried_pkg.checks")
        finally:
            sys.dont_write_bytecode = before

    def made(was, call, now):
        module = loaded(textwrap.dedent(was))
        try:
            call(module)
        except ValueError as error:
            failed = the_call_that_failed(error)
        fault = heard.HeardFault(failed, "planted", 0.0, 0.0)
        now = textwrap.dedent(now)
        line = next(n for n, text in enumerate(now.splitlines(), 1) if "# HERE" in text)
        rests = what_it_rests_on(now, failed.qualname, line, "ValueError", module=failed.module)
        source = heard.still_refuses_source(fault, rests)
        module = loaded(now)
        if not source:
            return None, module
        name = Path(heard.still_refuses_test(fault)).stem
        (tmp_path / "still.py").write_text(source)
        monkeypatch.delitem(sys.modules, "still", raising=False)
        importlib.invalidate_caches()
        sys.dont_write_bytecode, before = True, sys.dont_write_bytecode
        try:
            held = vars(importlib.import_module("still"))
        finally:
            sys.dont_write_bytecode = before
        traced = sys.gettrace()
        try:
            held[name]()
            return True, module
        except AssertionError:
            return False, module
        finally:
            assert sys.gettrace() is traced, "what was tracing before it still is"

    return made


FIRST = """
DONE = []
def first(rows, loud=False):
    if {check}:
        raise ValueError("none")  # HERE
    DONE.append(rows)
    return rows[0]
"""


@pytest.mark.parametrize(("check", "refuses"), [
    ("len(rows) == 0", True), ("not rows", True), ("len(rows) > 1", True), ("len(rows) > 3", True), ("any(not row for row in rows)", True),
    ("rows is None", True), ("rows and rows[0] == 4", True), ("rows and rows[-1] == 5", True),
    ("len(rows) > 0 and not rows", False), ("len(rows) < 0", False), ("rows == 'never'", False),
])
def test_a_check_that_can_never_refuse_is_told_from_one_that_does_and_nothing_past_it_is_run(still_refuses, check, refuses):
    was = FIRST.format(check="len(rows) > 0")
    found, module = still_refuses(was, lambda module: module.first([3, 6]), FIRST.format(check=check))
    assert found is refuses and module.DONE == [], "what comes after the check was never run"


@pytest.mark.parametrize(("value", "check"), [
    ("'abc'", "x == ''"), ("'abc'", "x == 'a'"), ("b'abc'", "x == b'abcabc'"), ("7", "x == 8"), ("7", "x == -7"), ("2.5", "x == 1.5"),
    ("True", "x is False"), ("None", "x == 0 and x is not False"), ("None", "x == ''"), ("{1, 2}", "x == set()"),
    ("{'a': 1, 'b': 2}", "x == {}"), ("{'a': 1}", "x == {'a': 0}"), ("(1, 2)", "x == ()"), ("[1, 2]", "x == [1, 3]"), ("[]", "x is None"),
    ("[['a']]", "x == [[]]"),
])
def test_what_it_is_tried_with(still_refuses, value, check):
    source = "def f(x):\n    if {check}:\n        raise ValueError('no')  # HERE\n    return x\n"
    found, _module = still_refuses(source.format(check="x is not ..."), lambda module: module.f(ast.literal_eval(value)), source.format(check=check))
    assert found is True


def test_only_what_it_rests_on_is_changed(still_refuses):
    source = "def f(x, y):\n    if {check}:\n        raise ValueError('no')  # HERE\n    return x\n"
    was = source.format(check="y is not ...")
    assert still_refuses(was, lambda module: module.f(1, 2), source.format(check="y == 3"))[0] is True
    inner = source.format(check="y == 2 and len([y]) == 1")
    assert still_refuses(was, lambda module: module.f(1, 2), inner)[0] is True, "what it was given is itself tried"


def test_an_objects_fields_are_tried_and_the_object_is_made_again_each_time(still_refuses):
    source = """
    class Basket:
        def __init__(self, items):
            self.items = items
        def first(self, /, at=0):
            if {check}:
                raise ValueError("empty")  # HERE
            return self.items[at]
    """
    was = source.format(check="len(self.items) > 0")
    for check, refuses in (("len(self.items) == 0", True), ("len(self.items) > 0 and not self.items", False), ("at == -1", True)):
        assert still_refuses(was, lambda module: module.Basket([1, 2]).first(), source.format(check=check))[0] is refuses
    changes = source.format(check="self.items.append(1) or len(self.items) > 9")
    assert still_refuses(was, lambda module: module.Basket([1, 2]).first(), changes)[0] is None, "a check that changes what is held is not tried"
    adds = source.format(check="len(self.items) > 9").replace("        if len", "        self.items += [1]\n            if len")
    assert "self.items += [1]" in adds
    assert still_refuses(was, lambda module: module.Basket([1, 2]).first(), adds)[0] is False, "nothing is left from one try for the next"


def test_one_that_catches_what_it_made_still_made_it_and_one_that_fails_first_did_not(still_refuses):
    was = FIRST.format(check="len(rows) > 0")
    catches = """
    DONE = []
    def first(rows, loud=False):
        try:
            if not rows:
                raise ValueError("none")  # HERE
        except Exception:
            DONE.append("caught")
        return 1
    """
    found, module = still_refuses(was, lambda module: module.first([3]), catches)
    assert found is True and module.DONE == []
    fails = "def first(rows, loud=False):\n    size = rows[90]\n    if size:\n        raise ValueError('none')  # HERE\n"
    assert still_refuses(was, lambda module: module.first([3]), fails)[0] is False


def test_it_is_not_written_where_the_call_cannot_be_tried_with_something_else():
    fault = heard.HeardFault(dataclasses.replace(CALL, keywords=(("rows", "[1]"),)), "notes", 0.0, 0.0)
    assert heard.still_refuses_source(fault, RESTS)
    for call, rests in ((fault.call, dataclasses.replace(RESTS, used=("ask",))), (dataclasses.replace(fault.call, star_args="(1,)"), RESTS),
                        (dataclasses.replace(fault.call, star_kwargs="{'a': 1}"), RESTS), (CALL, RESTS),
                        (fault.call, dataclasses.replace(RESTS, given=("other",), held=("self.gone", "KEPT")))):
        assert heard.still_refuses_source(dataclasses.replace(fault, call=call), rests) == ""
    assert heard.still_refuses_test(fault) == "tests/her_faults/" + heard.name_of(fault).replace("test_fault_", "test_still_refuses_")


def test_where_it_cannot_be_written_for_a_change_the_test_fails(tmp_path):
    source = 'def first(rows):\n    if rows:\n        raise ValueError("no")\n'
    fault = heard.HeardFault(dataclasses.replace(CALL, line=3, keywords=(("rows", "[1]"),)), "notes", 0.0, 0.0)
    rests = what_it_rests_on(source, "first", 3, "ValueError")
    keeps = mending._KeepsRefusing(fault, source, rests, tmp_path)
    assert "def _others" in keeps.tested({"core/notes.py": source})[keeps.test]
    gone = keeps.tested({"core/notes.py": source.replace('raise ValueError("no")', "pass")})
    assert "raise AssertionError" in gone[keeps.test] and "_others" not in gone[keeps.test]
