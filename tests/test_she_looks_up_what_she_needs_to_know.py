"""Her goal passes can look up what they need to know, in her library and on the web (26 November 2026).

Bryan: "Does Aura ever consult either the cortex or brainstem's llms ... Or the internet? Or internal Wikipedia? Not
just on whole problem sets but individual pieces of code and problems and issues." Her goal passes read her source and
her runtime's faults and nothing else. Now her way through a goal takes a step in her reference library and one on the
web, after reading her source and before changing it; each comes back with where it came from, and a step her model
writes no call for is let go.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from core.agency import her_goal_at_work as goals
from core.executive.her_own_passes import OWN_GOAL_TOOLS
from core.runtime.a_call_that_failed import FailedCall
from core.skills import her_draft
from core.skills.catalog_policy import HER_GOAL_TOOLS

pytestmark = pytest.mark.unit


def test_her_way_consults_before_it_changes_anything():
    way = list(goals.HER_WAY)
    assert way.index("read_source") < way.index("look_up") < way.index("search_the_web") < way.index("edit_draft")
    assert {"look_up", "search_the_web"} <= OWN_GOAL_TOOLS == HER_GOAL_TOOLS
    assert {"look_up", "search_the_web"} <= set(her_draft.tool_definitions())


def test_a_look_up_gives_each_passage_with_where_it_comes_from(monkeypatch):
    from core.knowledge import local_corpus

    hit = SimpleNamespace(title="Exec (system call)", source="wikipedia", snippet="An empty argument is passed as is.")
    monkeypatch.setattr(local_corpus, "get_local_corpus_store",
                        lambda: SimpleNamespace(search=lambda query, limit: [hit] if "argv" in query else []))
    found = asyncio.run(her_draft.LookUpSkill().execute({"query": "argv empty argument exec"}, {}))
    assert found["ok"] and found["found"] == 1 and found["text"] == "Exec (system call) (wikipedia): An empty argument is passed as is."
    none = asyncio.run(her_draft.LookUpSkill().execute({"query": "tide clocks"}, {}))
    assert none["ok"] and none["found"] == 0 and none["summary"] == "nothing in her library on this"


def test_a_web_search_gives_each_result_with_its_address_and_says_when_it_found_nothing(monkeypatch):
    from core.skills import web_search

    class Web:
        async def execute(self, params, context):
            assert context["origin"] == "her_goal_background" and params["retain"] is False
            if "nothing" in params["query"]:
                return {"ok": False, "error": "offline"}
            return {"ok": True, "results": [{"title": "subprocess", "url": "https://docs.python.org/3/library/subprocess.html",
                                             "snippet": "args should be a sequence of program arguments"}]}
    monkeypatch.setattr(web_search, "EnhancedWebSearchSkill", Web)
    found = asyncio.run(her_draft.SearchTheWebSkill().execute({"query": "python subprocess empty argument"}, {}))
    assert found["ok"] and "<https://docs.python.org/3/library/subprocess.html>" in found["text"]
    missed = asyncio.run(her_draft.SearchTheWebSkill().execute({"query": "nothing at all"}, {}))
    assert not missed["ok"] and "offline" in missed["error"]


def _looked_up(monkeypatch, record, call, source):
    from core.agency import mending_a_fault_of_hers as mending
    from core.runtime import service_access

    asked, saved = [], []

    class Engine:
        async def execute(self, tool, params, context):
            asked.append((tool, params["query"], context["origin"]))
            assert "Sam" not in json.dumps([params, context]), "nothing of the error's own words is asked with"
            if tool == "look_up":
                return {"ok": True, "text": "JSON (wikipedia): a decoder reads one value."}
            return {"ok": False, "error": "offline"}

    async def save(one):
        saved.append(one)

    monkeypatch.setattr(service_access, "optional_service", lambda name, default=None: Engine())
    monkeypatch.setattr(goals, "save", save)
    asyncio.run(mending._what_her_sources_say(record, SimpleNamespace(call=call), source))
    return asked, saved


READS = """import json as j
import sqlite3
from email import message_from_string
from core.notes import kept


def reads(text, at):
    found = kept(j.loads(message_from_string(text).as_string()), text.strip(), at())
    return sqlite3.connect(found)
"""


def _failed(line, error, message="Sam's letter: could not be read", codes=()):
    return FailedCall(module="core.letters", qualname="reads", file="core/letters.py", line=line, error_type=error,
                      error_message=message, codes=codes)


def test_a_fault_she_made_again_is_looked_up_once_before_she_mends_it(monkeypatch):
    """What her library and the web say goes on her goal, with where each came from, before any change is searched for;
    asked under her own goal work's origin, and once."""
    record = goals.GoalRecord(goal="Mend x", slug="x")
    call = _failed(8, "json.decoder.JSONDecodeError")
    asked, saved = _looked_up(monkeypatch, record, call, READS)
    again, _ = _looked_up(monkeypatch, record, call, READS)
    assert asked == [(tool, query, "her_goal_background") for query in ("json.loads JSONDecodeError", "email.message_from_string JSONDecodeError")
                     for tool in ("look_up", "search_the_web")] and again == [], "once"
    (entry,) = record.said
    assert entry["consulted"] and "JSON (wikipedia)" in entry["words"] and "Sam" not in entry["words"]
    assert "The web, of json.loads JSONDecodeError: nothing (offline)" in entry["words"]
    assert entry["searched"] == ["json.loads JSONDecodeError", "email.message_from_string JSONDecodeError"] and saved == [record]


def test_what_she_looks_up_is_worked_out_from_her_code_and_never_from_what_the_error_says():
    """Her model chose what was looked up until 30 November 2026, and where it gave nothing the error's own words were
    searched for, on the web too. They can hold what somebody said to her."""
    from core.self_modification.where_a_fault_lies import what_to_look_up

    codes = (("sqlite_errorname", "SQLITE_BUSY"), ("sqlite_errorcode", "5"), ("path", "/Users/sam/letters"))
    assert what_to_look_up(_failed(9, "sqlite3.OperationalError", codes=codes), READS) == ["sqlite3.connect OperationalError", "SQLITE_BUSY"]
    assert what_to_look_up(_failed(9, "sqlite3.OperationalError", codes=codes), "def reads(:") == ["SQLITE_BUSY"]
    # What is hers, what it was given, and what it asks of a value are not looked up.
    assert what_to_look_up(_failed(8, "builtins.ValueError"), READS.replace("j.loads", "str").replace("message_from_string", "kept")) == []


def test_where_there_is_nothing_to_look_up_nothing_is(monkeypatch):
    record = goals.GoalRecord(goal="Mend x", slug="x")
    asked, saved = _looked_up(monkeypatch, record, _failed(2, "builtins.KeyError"), "def reads(items):\n    return items['a']\n")
    assert asked == [] and saved == [] and record.said == []
