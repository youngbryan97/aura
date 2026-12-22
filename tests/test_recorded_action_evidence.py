"""The same admission must not be learned or retold as a completed effect."""

import json
import sqlite3
import time

import pytest

from core.agency.intention_loop import IntentionLoop
from core.runtime.recorded_action import recorded_action
from core.runtime.sqlite_support import connecting
from core.self import recent_activity


@pytest.mark.parametrize("fields", [
    {"status": "planning_only", "ok": True},
    {"status": "pending", "ok": True},
    {"status": "blocked_by_policy", "ok": True},
    {"deferred": True, "ok": True},
    {"verification": "unconfirmed", "ok": True},
    {"ok": True, "input_dispatched": False},
    {"ok": True, "result": {"status": "planning_only", "ok": True}},
    {"ok": True, "result": {"manual_reconciliation_required": True}},
    {"ok": True, "result": {"status": "success_unverified"}},
])
def test_planning_or_unsettled_returns_do_not_credit_the_tool_or_the_objective(fields, tmp_path, monkeypatch):
    for version in (fields, str(fields), json.dumps(fields)):
        verdict = recorded_action(version, True)
        assert not verdict.attempted and verdict.succeeded is None

    db = tmp_path / "intentions.db"
    loop = IntentionLoop(db_path=str(db))
    credited = []
    monkeypatch.setattr(loop, "_record_authorship", lambda *args: credited.append(args))
    ident = loop.intend("Use tool 'publish_report' to publish the report", drive="maintenance")
    loop.record_action(ident, "draft_report", {}, fields, True, 5)
    loop.observe(ident, observation="tool_succeeded", actual_outcome="The report was published successfully.")
    loop.revise(ident, success=True)
    assert not credited and not loop.carried_out()
    assert loop._capability_confidence("draft_report") == (0.5, 0)
    assert not loop._completed_intentions[-1].belief_updates
    monkeypatch.setattr(recent_activity, "_database", lambda: db)
    window = recent_activity.read_recent_activity()
    assert window.completed == 1 and window.with_successful_step == 0
    assert not window.tools and not window.subjects
    assert "published" not in recent_activity.describe_recent_activity(window)
    assert "I finished" not in recent_activity.narrate_recent_activity(window)


def test_dispatch_is_distinct_from_success_and_an_unconfirmed_effect_stays_open():
    dispatched = {"ok": True, "input_dispatched": True, "manual_reconciliation_required": True}
    assert recorded_action(dispatched, True).attempted
    assert recorded_action(dispatched, True).succeeded is None
    failed = {"ok": True, "result": {"ok": False, "input_dispatched": True}}
    assert recorded_action(failed, True).attempted and recorded_action(failed, True).succeeded is False
    assert recorded_action('{"ok": true', True).succeeded is None


def test_activity_uses_the_actual_step_and_filters_nonterminal_rows_before_the_limit(tmp_path, monkeypatch):
    db = tmp_path / "intentions.db"
    with connecting(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE intentions (intention, drive, status, completed_at, actual_outcome, actions_json)")
        now = time.time()
        for status, age, steps in [
            ("completed", 7200, [{"tool_name": "read_data", "success": True, "result": {"ok": True}}]),
            ("completed", 120, [{"tool_name": "write_data", "success": False, "result": {"ok": False}}]),
            ("deferred", 10, []), ("abandoned", 5, []), ("completed", -200, []),
        ]:
            conn.execute("INSERT INTO intentions VALUES (?, ?, ?, ?, ?, ?)",
                         ("Use tool 'erase_data'", "maintenance", status, now - age, "", json.dumps(steps)))
    monkeypatch.setattr(recent_activity, "_database", lambda: db)
    window = recent_activity.read_recent_activity(limit=2)
    assert window.completed == 2 and window.with_successful_step == 1
    assert window.tools == (("read_data", 1),) and not window.subjects
    assert "2.0 hours" in recent_activity.describe_recent_activity(window)


@pytest.mark.asyncio
async def test_unbacked_completions_cannot_become_work_receipts(monkeypatch):
    from core.brain.observable_registry import _read_recent_activity
    from core.conversation.surface_disposition import turn_tool_receipts
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody

    window = recent_activity.ActivityWindow(completed=42, with_successful_step=0)
    monkeypatch.setattr(recent_activity, "read_recent_activity", lambda **kwargs: window)
    with bind_turn_evidence_custody(session_id="audit", turn_id="no-work"):
        assert "42 intentions" in await _read_recent_activity("What have you been doing?")
        assert not turn_tool_receipts()
