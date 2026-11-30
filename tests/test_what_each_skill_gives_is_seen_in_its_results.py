"""What each skill gives is learned from its results, by name and type, and none of what they hold is kept
(core/skills/what_each_gives.py). Everything here is made up."""
import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from core.skills import what_each_gives as gives

HERE = __name__


def a_skill_gives():
    """The words a skill in this module writes for what it gives, with one in a function inside it."""
    def inside():
        return {"nested_table": 1}

    return {"ok": True, "table": [], "how_many": 2, "share": 0.5, "found": True, "note": "", "by_day": {}, "none": None, **inside()}


class ASkill:
    @staticmethod
    def of_it():
        return "from_a_static_method"

    @property
    def held(self):
        return {"from_a_property": 1}


@pytest.fixture(autouse=True)
def nothing_seen(monkeypatch):
    kept = {}
    monkeypatch.setattr(gives, "_SEEN", {})
    monkeypatch.setattr(gives, "_WORDS", {})

    def change(name, how, **_how):
        kept[name] = json.loads(json.dumps(how(dict(kept.get(name) or {}))))
        return kept[name]

    monkeypatch.setattr("core.runtime.what_she_learned.change", change)
    monkeypatch.setattr("core.runtime.what_she_learned.recall", lambda name, **_how: dict(kept.get(name) or {}))
    return kept


def test_what_a_result_holds_is_learned_by_name_and_type():
    result = {**a_skill_gives(), "table": [1.5, 2.0], "note": "the tide is out", "by_day": {"monday": 1}}
    assert gives.note("tides", HERE, result) is True
    assert gives.what_each_has_given()["tides"] == {
        "ok": "boolean", "table": "array of number", "how_many": "integer", "share": "number", "found": "boolean",
        "note": "string", "by_day": "object", "nested_table": "integer"}
    assert gives.note("tides", HERE, result) is False, "there is nothing new to keep"


def test_no_name_that_is_not_written_in_the_skills_own_code_is_kept(nothing_seen):
    """A result can be keyed by what somebody said, by a file of theirs or by an address."""
    # Put together here, since what is written out in this module is written in the skill's own code. One could be a field.
    private = {" ".join(["sam's", "locker", "4471"]): 1, "/".join(["", "home", "sam", "diary"]): "x", "@".join(["heron", "example.org"]): [1],
               "_".join(["sam", "4471"]): 1, 7: "x", "": 1}
    gives.note("tides", HERE, {"ok": True, "found": True, **private})
    gives.keep("tides")
    assert gives.what_each_has_given() == {"tides": {"ok": "boolean", "found": "boolean"}}
    assert json.dumps(nothing_seen).count("sam") == 0 and "4471" not in json.dumps(nothing_seen) and "heron" not in json.dumps(nothing_seen)


def test_no_name_that_could_not_be_a_fields_is_kept_though_it_is_written_there():
    assert {"two words", "a/path", "a@place"} <= gives._written_in(HERE)
    gives.note("tides", HERE, {"ok": True, "two words": 1, "a/path": 1, "a@place": 1})
    assert gives.what_each_has_given() == {"tides": {"ok": "boolean"}}


def test_nothing_a_result_holds_is_kept(nothing_seen):
    gives.note("tides", HERE, {"ok": True, "note": "heron-lantern-7731", "table": ["heron-lantern-7731"], "by_day": {"heron-lantern-7731": 1}})
    gives.keep("tides")
    assert "heron" not in json.dumps(nothing_seen) and "heron" not in repr(gives._SEEN)


def test_the_words_of_a_module_are_those_in_all_its_own_functions():
    words = gives._written_in(HERE)
    assert {"nested_table", "from_a_static_method", "from_a_property"} <= words
    assert "what-each-skill-gives" not in gives._written_in("core.runtime.lockdep") and gives._written_in("no.such.module") == frozenset()


@pytest.mark.parametrize("result", [{"ok": False, "note": "x"}, {"note": "x"}, {"ok": 1, "note": "x"}, "done", None, [1], {}])
def test_only_what_did_what_it_was_asked_is_learned_from(result):
    assert gives.note("tides", HERE, result) is False and gives.what_each_has_given() == {}


def test_with_no_module_to_read_nothing_is_learned():
    assert gives.note("tides", "", {"ok": True, "note": "x"}) is False
    assert gives.note("tides", "no.such.module", {"ok": True, "note": "x"}) is False


@pytest.mark.parametrize(("values", "kind"), [
    ([[], [1]], "array of integer"), ([[1], []], "array of integer"), ([[1], ["a"]], "array of integer or array of string"),
    ([1, 2], "integer"), ([1, "a"], "integer or string"), (["a", None], "string"), ([[1, "a"]], "array"), ([(1, 2)], "array of integer"),
])
def test_types_seen_apart_are_told_together_the_same_seen_and_kept(values, kind):
    for value in values:
        gives.note("tides", HERE, {"ok": True, "table": value})
        gives.keep("tides")
    assert gives.what_each_has_given()["tides"]["table"] == kind
    gives._SEEN.clear()
    assert gives.what_each_has_given()["tides"]["table"] == kind, "and after she is started again"


def test_what_was_kept_before_is_kept_with_what_is_new(nothing_seen):
    nothing_seen[gives.KEPT] = {"tides": {"note": "string"}, "another": {"found": "boolean"}}
    gives.note("tides", HERE, {"ok": True, "note": 1, "found": True})
    gives.keep("tides")
    assert nothing_seen[gives.KEPT] == {"tides": {"note": "integer or string", "found": "boolean", "ok": "boolean"}, "another": {"found": "boolean"}}


def test_no_more_is_kept_of_one_skill_than_there_is_room_for(monkeypatch, nothing_seen):
    monkeypatch.setattr(gives, "MOST", 2)
    assert gives.note("tides", HERE, {"ok": True, "found": True, "note": "x", "how_many": 1}) is True
    assert len(gives.what_each_has_given()["tides"]) == 2
    assert gives.note("tides", HERE, {"ok": True, "found": True, "note": "x", "how_many": 1}) is False
    gives.keep("tides")
    assert len(nothing_seen[gives.KEPT]["tides"]) == 2


def test_it_is_kept_off_her_event_loop_and_only_where_there_is_something_new(monkeypatch):
    from core.runtime import action_executor

    threads = []
    monkeypatch.setattr(gives, "keep", lambda skill: threads.append((skill, threading.get_ident())))
    engine = SimpleNamespace(skills={"tides": SimpleNamespace(module_path=HERE, result_schema_def={}, declares_its_result=False)})

    async def results():
        for _ in range(3):
            action_executor._check_what_the_skill_gave_back(engine, "tides", {"ok": True, "found": True})
        action_executor._check_what_the_skill_gave_back(engine, "not there", {"ok": True, "found": True})
        for _ in range(50):
            await asyncio.sleep(0.01)
            if threads:
                break
        return threading.get_ident()

    loop_thread = asyncio.run(results())
    assert [skill for skill, _thread in threads] == ["tides"] and threads[0][1] != loop_thread


def test_a_result_is_given_back_whatever_goes_wrong_in_noting_it(monkeypatch):
    from core.runtime import action_executor

    monkeypatch.setattr(gives, "note", lambda *_args: (_ for _ in ()).throw(RuntimeError("no")))
    engine = SimpleNamespace(skills={"tides": SimpleNamespace(module_path=HERE, result_schema_def={}, declares_its_result=False)})
    assert action_executor._check_what_the_skill_gave_back(engine, "tides", {"ok": True}) is None


def test_the_map_of_what_she_can_do_says_what_each_has_given(monkeypatch):
    from core.capability_engine import SkillMetadata
    from core.cognition import invoking_herself
    from core.cognition.what_she_can_do import SKILL, what_she_can_do

    monkeypatch.setattr(invoking_herself, "_engine", lambda: SimpleNamespace(skills={"tides": SkillMetadata(name="tides", description="Reads tides.")}))
    gives.note("tides", HERE, {"ok": True, "table": [1.5]})
    assert what_she_can_do()[f"{SKILL}:tides"].gave == {"ok": "boolean", "table": "array of number"}
