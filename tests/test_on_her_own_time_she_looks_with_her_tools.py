"""What she says on her own time is said with tools of hers to look with, and she can read what she has made.

LIVE 28 November 2026, a run tracker she had made that morning on her mind, her model twice wrote a call to read its
page in a turn that offered it nothing to call. Nothing ran, and she told Bryan "I can't read your project files ...
Paste the relevant code." Her turn on her own time had no tools, and no skill of hers read a program she had made.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from core.brain import her_unprompted_turn as turn
from core.skills import what_she_made
from core.skills.what_she_made import WhatSheMadeSkill, made_by_her, read_of
from interface.routes.her_own_time import ORIGIN, SHE_LOOKS_WITH

TRACKER = {
    "title": "Run tracker",
    "asked": "a little app to log my runs, distance and time, and show my pace",
    "design": {"name": "Run tracker", "kind": "app", "about": "Logs runs and shows the pace of each.",
               "rules": [{"says": "A pace is time over distance.", "of": "show my pace"}],
               "controls": [{"input": "Add run", "does": "adds the run typed in"}],
               "state": {"runs": []}},
    "parts": {"tests": "test('a pace is time over distance', ...)", "functions": {"pace": "pace(run) { return run.min / run.km; }"}},
    "tried": [{"name": "a pace is time over distance", "ok": True},
              {"name": "it can be filled from how it opens", "ok": False, "why": "the Add run button did nothing"}],
    "built": ["A pace is time over distance."],
}


def _keep(root: Path, folder: str, record: dict) -> Path:
    (root / folder).mkdir(parents=True)
    (root / folder / "program.json").write_text(json.dumps(record), encoding="utf-8")
    return root / folder


@pytest.fixture
def made(tmp_path, monkeypatch):
    root = tmp_path / "live_apps"
    _keep(root, "run-tracker", TRACKER)
    _keep(root, "not-hers", {"title": "kept by another maker"})
    monkeypatch.setattr(what_she_made, "_roots", lambda: [root])
    return root


def _ran(params):
    return asyncio.run(WhatSheMadeSkill().execute(params, {}))


def test_what_she_made_is_listed_with_how_its_checks_stood(made):
    (folder, record), = made_by_her([made])
    assert folder.name == "run-tracker" and record["title"] == "Run tracker"
    listed = _ran({})
    assert listed["ok"] and listed["programs"] == 1
    assert "Run tracker: run-tracker (app), 1 of 2 checks held" in listed["text"]


def test_she_reads_one_by_words_of_what_it_was_asked_as(made):
    stands = _ran({"name": "the app that logs my runs"})
    assert stands["program"] == "Run tracker" and stands["part"] == "how it stands"
    assert "1 of 2 of its checks held" in stands["text"]
    assert "fails: it can be filled from how it opens: the Add run button did nothing" in stands["text"]
    assert stands["where"] == str(made / "run-tracker")


@pytest.mark.parametrize(("part", "has"), [
    ("design", 'rule: A pace is time over distance. (from "show my pace")'),
    ("tests", "test('a pace is time over distance', ...)"),
    ("code", "pace(run) { return run.min / run.km; }"),
])
def test_each_part_of_it_is_read_as_it_is_kept(made, part, has):
    assert has in _ran({"name": "run-tracker", "part": part})["text"]
    assert has in "\n".join(read_of(made / "run-tracker", TRACKER, part))


def test_a_name_she_did_not_make_is_answered_with_what_she_did(made):
    answer = _ran({"name": "zeppelin"})
    assert answer["ok"] and answer["found"] is False
    assert "Run tracker" in answer["summary"]


@pytest.fixture
def her_engine():
    from core.capabilities.permission_model import PermissionRiskModel
    from core.capability_engine import CapabilityEngine
    from core.container import ServiceContainer

    engine = CapabilityEngine()
    ServiceContainer.register_instance("capability_engine", engine, required=False)
    ServiceContainer.register_instance("permission_model", PermissionRiskModel(), required=False)
    yield engine
    ServiceContainer.unregister("capability_engine")
    ServiceContainer.unregister("permission_model")


def test_each_tool_she_looks_with_is_hers_and_only_reads(her_engine):
    offered = turn.her_tool_definitions(SHE_LOOKS_WITH)
    assert set(offered) == set(SHE_LOOKS_WITH)
    for name in SHE_LOOKS_WITH:
        assert her_engine.skills[name].effect_scope == "read_only", name
        assert offered[name]["description"] and offered[name]["parameters"]["type"] == "object"
    assert set(offered["what_she_made"]["parameters"]["properties"]) == {"name", "part"}
    assert turn.her_tool_definitions(["no_such_skill"]) == {}


def test_the_grant_names_exactly_what_she_looks_with_on_her_own_time():
    from core.executive.standing_authority import OWN_TIME_ORIGIN, OWN_TIME_TOOLS, carries_bryans_standing_yes

    assert OWN_TIME_TOOLS == set(SHE_LOOKS_WITH) and OWN_TIME_ORIGIN == ORIGIN
    assert all(carries_bryans_standing_yes(ORIGIN, name) for name in SHE_LOOKS_WITH)
    assert not carries_bryans_standing_yes(ORIGIN, "edit_draft")
    assert not carries_bryans_standing_yes("autonomous_initiative", "what_she_made")


@pytest.mark.asyncio
@pytest.mark.parametrize(("tool", "args", "origin"), [
    ("edit_draft", {"path": "core/x.py", "old_text": "a", "new_text": "b"}, ORIGIN),
    ("search_the_web", {"query": "pace"}, ORIGIN),
    ("read_source", {"path": "/etc/hosts"}, ORIGIN),
    ("find_in_source", {"pattern": "x", "where": "../.."}, ORIGIN),
    ("read_source", {"path": "core/x.py", "mode": "w"}, ORIGIN),
    ("what_she_made", {"name": "run tracker"}, "autonomous_initiative"),
])
async def test_the_grant_lets_her_read_and_nothing_else(tool, args, origin):
    from core.executive.execution_policy import classify_execution_risk, resolve_execution_effect_scope
    from core.executive.standing_authority import OWN_TIME_GRANT
    from tests.test_standing_authority import _manager

    scope = resolve_execution_effect_scope(tool, args)
    decision = await _manager().issue_child_lease(tool, args, origin=origin, effect_scope=scope,
                                                  risk_level=classify_execution_risk(tool, args, effect_scope=scope))
    assert not (decision.approved and decision.grant_id == OWN_TIME_GRANT)


@pytest.mark.asyncio
@pytest.mark.parametrize(("tool", "args"), [("what_she_made", {"name": "run tracker"}), ("look_up", {"query": "pace"}),
                                            ("read_source", {"path": "core/x.py"}),
                                            ("find_in_source", {"pattern": "evict", "where": "core"})])
async def test_the_grant_holds_a_lease_for_each_read(tool, args):
    from core.executive.execution_policy import classify_execution_risk, resolve_execution_effect_scope
    from core.executive.standing_authority import OWN_TIME_GRANT
    from tests.test_standing_authority import _manager

    scope = resolve_execution_effect_scope(tool, args)
    decision = await _manager().issue_child_lease(tool, args, origin=ORIGIN, effect_scope=scope,
                                                  risk_level=classify_execution_risk(tool, args, effect_scope=scope))
    assert decision.approved and decision.grant_id == OWN_TIME_GRANT, decision.reason


@pytest.mark.asyncio
async def test_her_capability_engine_runs_what_she_made_on_her_own_time_and_not_from_nowhere(her_engine, made):
    """Without a grant for her own time, her executive vetoed the call: "standing_authority_denied:
    no_matching_standing_grant" (this test, before the grant, 28 November 2026)."""
    ran = await her_engine.execute("what_she_made", {"name": "run tracker"},
                                   context={"origin": ORIGIN, "requested_by": "aura", "authorised_effect_scope": "read_only"})
    assert ran.get("ok") is True, ran
    assert "1 of 2 of its checks held" in str(ran.get("text") or ran)
    elsewhere = await her_engine.execute("what_she_made", {"name": "run tracker"},
                                         context={"origin": "autonomous_initiative", "requested_by": "aura"})
    assert elsewhere.get("ok") is not True, elsewhere


class _HerCortex:
    def __init__(self, result):
        self.result, self.asked = result, {}

    async def think_and_act(self, objective, **kwargs):
        self.asked = {"objective": objective, **kwargs}
        return self.result


def test_her_own_time_turn_offers_her_tools_and_may_only_read(monkeypatch, her_engine):
    cortex = _HerCortex({"content": "Its Add run button does nothing yet; that is the one check left.",
                         "tool_calls": [{"tool": "what_she_made", "args": {"name": "run tracker"}, "result": "1 of 2"}]})
    monkeypatch.setattr("core.together.remarks.said_since", lambda began: [])
    gate = type("Gate", (), {"_mlx_client": cortex})()
    monkeypatch.setattr("core.runtime.service_access.resolve_inference_gate", lambda default=None: gate)
    monkeypatch.setattr("core.brain.llm_health_router.a_person_is_waiting_for_her_model", lambda: False)

    async def lease(**_kwargs):
        return object()

    monkeypatch.setattr("core.brain.llm_health_router.acquire_external_generation_gate_lease", lease)
    monkeypatch.setattr("core.brain.llm_health_router.release_external_generation_gate_lease", lambda _lease: None)

    said = asyncio.run(turn.her_turn_with_her_tools("", '{"thought": "the run tracker"}', tools=SHE_LOOKS_WITH,
                                                    origin=ORIGIN, least_s=1.0))

    assert said.startswith("Its Add run button")
    asked = cortex.asked
    assert set(asked["tools"]) == set(SHE_LOOKS_WITH)
    assert asked["origin"] == asked["context"]["origin"] == ORIGIN
    assert asked["context"]["authorised_effect_scope"] == "read_only"
    assert asked["max_turns"] == turn._WITH_HER_TOOLS_GENERATIONS and asked["native_tools_only"] is True


def test_with_none_of_her_tools_registered_her_turn_is_as_it_was(monkeypatch):
    from core.container import ServiceContainer

    ServiceContainer.unregister("capability_engine")
    asked = {}

    async def on_her_cortex(messages, **kwargs):
        asked.update(messages=messages, **kwargs)
        return "A thought of hers."

    monkeypatch.setattr(turn, "on_her_cortex", on_her_cortex)
    monkeypatch.setattr("core.together.remarks.said_since", lambda began: [])
    said = asyncio.run(turn.her_turn_with_her_tools("", "reading", tools=SHE_LOOKS_WITH, origin=ORIGIN, least_s=1.0))
    assert said == "A thought of hers." and asked["origin"] == ORIGIN
