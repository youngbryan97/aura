"""Governed reading and grounded speech are separate operations on Aura's own time."""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest

from core.executive.standing_authority import OWN_TIME_TOOLS
from core.skills import what_she_made
from core.skills.what_she_made import WhatSheMadeSkill, made_by_her, read_of
from interface.routes.her_own_time import ORIGIN, _asks, _tell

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
    for name in OWN_TIME_TOOLS:
        assert her_engine.skills[name].effect_scope == "read_only", name


def test_the_grant_names_exactly_what_she_looks_with_on_her_own_time():
    from core.executive.standing_authority import OWN_TIME_ORIGIN, carries_bryans_standing_yes

    assert OWN_TIME_ORIGIN == ORIGIN
    assert all(carries_bryans_standing_yes(ORIGIN, name) for name in OWN_TIME_TOOLS)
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


@pytest.mark.asyncio
async def test_unsolicited_chat_returns_new_checked_evidence_to_the_exchange_that_asked(monkeypatch, tmp_path):
    from dataclasses import asdict, replace
    from types import SimpleNamespace

    from core.agency.her_own_time import HerOwnTime, recorded_action_account
    from core.agency.what_she_could_do import things_to_tell
    from core.conversation import sitting
    from core.epistemics.checked_answer import AnswerEvidence, Reading
    from interface.routes import her_own_time

    now = time.time()
    question = "How many sides does a triangle have?"
    exchange = sitting.DeskConversation("desk", "owner", "exchange", now - 1, user_message=question)
    monkeypatch.setattr(sitting, "_LAST_DESK_CONVERSATION", exchange)
    monkeypatch.setattr(her_own_time, "foreground_activity_reason", lambda: "")
    delivered = []

    async def unexpected(*args, **kwargs):
        pytest.fail("A follow-up should not use language generation")

    async def emit(words, **kwargs):
        assert sitting.desk_context().conversation == exchange
        assert kwargs["metadata"]["transcript_exchange_id"] == exchange.exchange_id
        assert kwargs["metadata"]["keep_in_transcript"] is True
        delivered.append(words)
        return {"ok": True, "action": "released", "target": "primary", "output_receipt_id": "kept"}

    monkeypatch.setattr("core.brain.her_unprompted_turn.her_turn_on", unexpected)
    monkeypatch.setattr("core.runtime.service_access.resolve_orchestrator", lambda: SimpleNamespace(emit_spontaneous_message=emit))
    reflection = {"about": "check the stored record", "what": "It was interesting.", "thought": True,
                  "outcome": {"what_you_did": "check the stored record", "why_you_did_it": "It ranked first.",
                              "what_came_of_it": "one source was checked", "decision": {"id": "read:record", "at": now}}}
    assert recorded_action_account(reflection).endswith("One source was checked.")
    assert not await _tell(reflection)

    evidence = AnswerEvidence(question, "Three sides.", (Reading("record:triangle", "sha"),))
    result = {"about": question, "what": "Unrelated summary.", "at": now, "outcome": {"inquiry_evidence": asdict(evidence)}}
    assert not await _tell({"about": question, "what": "Unverified note.", "at": now})
    assert not await _tell({**result, "about": "How many sides does a hexagon have?"})
    assert not await _tell({**result, "at": now - 2})
    expired = {**result, "outcome": {"inquiry_evidence": asdict(replace(evidence, valid_on="2000-01-01"))}}
    assert not await _tell(expired)
    monkeypatch.setattr(sitting, "_LAST_DESK_CONVERSATION", replace(exchange, user_message="Thanks for playing."))
    assert not await _tell(result)
    monkeypatch.setattr(sitting, "_LAST_DESK_CONVERSATION", replace(exchange, work_subject_id="other"))
    assert not await _tell(result)
    monkeypatch.setattr(sitting, "_LAST_DESK_CONVERSATION", None)
    assert not await _tell(result)
    monkeypatch.setattr(sitting, "_LAST_DESK_CONVERSATION", exchange)

    hers = HerOwnTime(path=tmp_path / "journal.json")
    hers.found = [result, reflection, {**result, "about": "unrelated"}]
    (option,) = things_to_tell(hers, _tell, lambda: 1.0, fits=her_own_time._fits_conversation)
    assert option.does is not None
    outcome = await option.does()
    assert outcome.got == 0.5 and outcome.evidence == ("kept",)
    assert delivered == ["I checked this after we spoke. Three sides."]
    assert reflection in hers.found and result not in hers.found


@pytest.mark.asyncio
@pytest.mark.parametrize(("decision", "expected"), [("act", "program_changed"), ("ask_first", "talk"), ("talk", "talk")])
async def test_own_time_goal_preserves_the_effect_readers_abstention(monkeypatch, decision, expected):
    from types import SimpleNamespace

    from core.runtime.what_this_turn_asks import Asked
    from interface.routes import her_own_time

    goal = "Make the draft easier to change"
    kept = {}

    async def read(said, before, *, client):
        return Asked(said, "program_changed", decision)

    reader = SimpleNamespace(ready=lambda client: True, read=read)
    monkeypatch.setattr(her_own_time, "_READ", kept)
    monkeypatch.setattr("interface.routes.chat_what_is_asked.her_client", object)
    monkeypatch.setattr("core.understanding.what_is_asked.get_what_is_asked", lambda: reader)

    assert await _asks(goal) == expected
    assert kept == {goal: expected}


@pytest.mark.asyncio
@pytest.mark.parametrize("checked", [False, True])
async def test_retained_inquiry_settles_the_goal_after_restart_without_another_pass(tmp_path, service_container, checked):
    from core.agency.her_goal_at_work import slug_of
    from core.agency.her_inquiries import ANSWERED, LET_GO, AnswerEvidence, Question, Reading
    from core.agency.her_own_time import HerOwnTime
    from core.agency.what_she_could_do import act_of_a_goal
    from core.container import ServiceContainer
    from core.goals.goal_engine import GoalEngine

    engine = GoalEngine(db_path=str(tmp_path / "goals.sqlite3"))
    ServiceContainer.register_instance("goal_engine", engine, required=False)
    about = "How many sides does a triangle have?"
    goal = await engine.add_goal(about)
    path = tmp_path / "own-time.json"
    hers = HerOwnTime(path=path)
    assert await hers.restore()
    inquiry = hers.inquiry(f"goal:{slug_of(about)}", about)
    evidence = AnswerEvidence(about, "Three.", (Reading("program:integer-check", "known-digest"),)) if checked else None
    inquiry.questions.append(Question(about, about, ANSWERED if checked else LET_GO, evidence=evidence))
    await hers.keep()

    restored = HerOwnTime(path=path)
    assert await restored.restore()

    async def unavailable(*args, **kwargs):
        pytest.fail("settled inquiry needs neither classification nor another source pass")

    assert await act_of_a_goal(about, hers=restored, asks=unavailable, looks=unavailable, goal_id=goal["id"]) is None
    saved = await asyncio.to_thread(engine.get_goal, goal["id"])
    assert saved["status"] == ("completed" if checked else "blocked")
    assert saved["progress"] == float(checked)
    assert ("program:integer-check" in saved["evidence"]) is checked
    assert await act_of_a_goal(about, hers=restored, asks=unavailable, looks=unavailable, goal_id=goal["id"]) is None
    assert await asyncio.to_thread(engine.get_goal, goal["id"]) == saved
