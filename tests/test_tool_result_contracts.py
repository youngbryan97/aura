import pytest

from core.runtime.skill_contract import SkillExecutionResult, SkillStatus
from core.runtime.tool_result_contracts import (
    compact_result_payload,
    observed_adapter_return,
    tool_execution_outcome,
)


@pytest.mark.parametrize(("output", "expected"), [
    ({"ok": True}, True),
    ({"ok": False}, False),
    ({"ok": True, "status": "completed"}, True),
    ({"ok": False, "status": "failed"}, False),
    ({"ok": False, "status": "completed"}, None),
    ({"ok": True, "status": "queued"}, None),
    ({"ok": True, "deferred": True}, None),
    ({"ok": True, "result": {"manual_reconciliation_required": True}}, None),
    ({"ok": False, "status": "blocked_by_policy"}, None),
    ({"ok": False, "status": "needs_human_approval"}, None),
    ({"ok": False, "status": "success_unverified"}, None),
    ({"status": "completed"}, None),
    (SkillExecutionResult("test_skill", SkillStatus.SUCCESS_VERIFIED), True),
    (SkillExecutionResult("test_skill", SkillStatus.FAILED_RECOVERABLE), False),
])
def test_adapter_outcome_requires_an_explicit_terminal_return(output, expected):
    assert observed_adapter_return(output) is expected


def test_a_timeout_is_unresolved_even_with_a_conflicting_success_bit():
    raw = {"ok": True, "status": "timeout"}
    assert tool_execution_outcome(raw) == "unknown:timeout"
    assert compact_result_payload(raw) == {"ok": False, "status": "timeout"}
    assert raw["ok"] is True


def test_compact_result_payload_preserves_task_tracking_fields():
    payload = compact_result_payload(
        {
            "status": "started",
            "summary": "I started the task and attached a commitment.",
            "task_id": "task-123",
            "commitment_id": "commit-456",
            "objective": "Fix the failing pytest in core/runtime/conversation_support.py",
            "error": "",
        }
    )

    assert payload["status"] == "started"
    assert payload["task_id"] == "task-123"
    assert payload["commitment_id"] == "commit-456"
    assert payload["objective"] == "Fix the failing pytest in core/runtime/conversation_support.py"
    assert "started the task" in payload["summary"]


def test_compact_result_payload_preserves_execution_loop_signals():
    payload = compact_result_payload(
        {
            "status": "completed",
            "phase": "repairing",
            "active_step": "Re-run the failing pytest",
            "steps_completed": 2,
            "steps_total": 3,
            "repair_count": 1,
            "evidence": [
                "[Inspect failing assertion]: AssertionError: expected coding block",
                "[Re-run pytest]: 1 passed in 0.40s",
            ],
            "files": [
                "core/runtime/conversation_support.py",
                "tests/test_runtime_service_access.py",
            ],
        }
    )

    assert payload["phase"] == "repairing"
    assert payload["steps_completed"] == 2
    assert payload["steps_total"] == 3
    assert payload["repair_count"] == 1
    assert "conversation_support.py" in payload["files"][0]
    assert "AssertionError" in payload["evidence"][0]
