"""The effect ledger has a writer and a reader, and they are the same ledger.

``TurnOutcome.declare_effect`` and ``observe_effect`` were defined, documented,
thread-safe, ContextVar-scoped — and called by nothing in production. A
structure that correct and that empty is the recurring defect in this codebase:
a channel with a writer and no reader, or in this case neither.

These tests hold both ends. If the desktop lane stops recording, or the reply
guard stops asking, one of them fails.
"""

from __future__ import annotations

import pytest

from core.conversation.effect_claim import render_effect_claims
from core.epistemics.turn_effects import (
    record_verified_effects,
    turn_effect_evidence,
    turn_has_verified_effect,
)
from core.runtime.turn_outcome import (
    OutcomeStatus,
    TurnOutcome,
    VerificationGrade,
    bind_turn,
)


def test_no_bound_turn_reports_no_evidence() -> None:
    """The conservative direction: a lost ledger is not evidence of an effect."""

    assert turn_has_verified_effect() is False
    assert turn_effect_evidence()["bound"] is False


def test_verified_receipt_becomes_confirmed_evidence() -> None:
    with bind_turn(TurnOutcome("t-verified", origin="test")):
        recorded = record_verified_effects(
            [
                {
                    "action": "write_text_file",
                    "ok": True,
                    "effect_verified": True,
                    "index": 0,
                    "effect_evidence": "path=/tmp/x.txt;bytes=12",
                }
            ]
        )
        assert recorded == 1
        assert turn_has_verified_effect() is True
        evidence = turn_effect_evidence()
        assert evidence["verified_effects"] == 1
        assert "path=/tmp/x.txt" in evidence["confirmed"][0]["observed"]


def test_failed_receipt_is_recorded_but_never_counts_as_evidence() -> None:
    """A step that ran and did not verify must not license a completion claim.

    This is the whole distinction the grade exists for: ASSERTED means a
    component told us, and a component reporting its own success is the claim
    under test rather than evidence for it.
    """

    with bind_turn(TurnOutcome("t-failed", origin="test")) as outcome:
        record_verified_effects(
            [
                {
                    "action": "create_folder",
                    "ok": False,
                    "index": 0,
                    "result": {
                        "error": "denied",
                        "retryable": False,
                    },
                }
            ]
        )
        assert turn_has_verified_effect() is False
        evidence = turn_effect_evidence()
        assert evidence["declared_effects"] == 1
        assert evidence["verified_effects"] == 0
        receipt = outcome.finalize(subsystem="test")
        assert receipt.status is OutcomeStatus.TERMINAL_FAILURE
        assert receipt.rationale == "requested_effect_observed_failed"
        assert receipt.observed_effects == ("denied",)


@pytest.mark.parametrize("result", [
    {"effect_verified": False, "input_dispatched": True},
    {"input_dispatched": False, "effect_verified": True},
    {"simulated": True},
    {"dry_run": True},
    {"already_true_at_the_start": "document present"},
])
def test_a_contradictory_step_cannot_supply_a_completed_effect(result) -> None:
    receipts = [{"action": "write_text_file", "ok": True, "effect_verified": True,
                 "result": {"path": "/tmp/document.txt", **result}}]
    with bind_turn(TurnOutcome("t-not-performed", origin="test")):
        assert record_verified_effects(receipts) == 0
        assert not turn_has_verified_effect()
        assert render_effect_claims(receipts) == ""


def test_nested_unconfirmed_effect_is_not_a_retryable_failure():
    receipt = {"action": "write_text_file", "ok": True,
               "result": {"ok": True, "path": "/tmp/x", "manual_reconciliation_required": True}}
    with bind_turn(TurnOutcome("unknown-effect", origin="test")) as outcome:
        assert record_verified_effects([receipt]) == 0
        assert render_effect_claims([receipt]) == ""
        assert outcome.finalize(subsystem="test").status is OutcomeStatus.UNKNOWN


def test_retryable_failed_receipt_is_known_and_retryable() -> None:
    with bind_turn(TurnOutcome("t-retryable", origin="test")) as outcome:
        record_verified_effects(
            [
                {
                    "action": "open_app",
                    "ok": False,
                    "index": 0,
                    "result": {
                        "error": "window service temporarily unavailable",
                        "retryable": True,
                    },
                }
            ]
        )
        receipt = outcome.finalize(subsystem="test")
        assert receipt.status is OutcomeStatus.RETRYABLE_FAILURE
        assert receipt.rationale == "requested_effect_observed_failed"


def test_asserted_grade_alone_does_not_confirm() -> None:
    with bind_turn(TurnOutcome("t-asserted", origin="test")) as outcome:
        outcome.observe_effect(
            "tool:said_so", "the tool returned ok", verification=VerificationGrade.ASSERTED
        )
        assert turn_has_verified_effect() is False


def test_ledger_is_scoped_to_its_own_turn() -> None:
    with bind_turn(TurnOutcome("t-one", origin="test")):
        record_verified_effects([{"action": "open_app", "ok": True, "effect_verified": True, "index": 0}])
        assert turn_has_verified_effect() is True
    with bind_turn(TurnOutcome("t-two", origin="test")):
        assert turn_has_verified_effect() is False


def test_desktop_lane_records_through_the_durable_receipt_seam() -> None:
    """The wiring itself, not a re-implementation of it.

    ``_emit_durable_step_receipt`` is the one method every desktop step receipt
    passes through, which is why the ledger hook lives there. This asserts the
    hook is present in that method rather than beside one of the seven append
    sites, because a lane added later inherits it only if it is here.
    """

    import inspect

    from core.skills.desktop_task import DesktopTaskSkill

    source = inspect.getsource(DesktopTaskSkill._emit_durable_step_receipt)
    assert "record_verified_effects" in source


def test_reply_guard_reads_the_turns_record_not_a_lane_local_list() -> None:
    """The reader end, asserted against the chat module's own source: the record her reply is held against is the
    turn's custody (core/epistemics/what_her_record_refutes.py), read off her event loop."""

    import inspect

    import interface.routes.chat as chat
    from core.epistemics import what_her_record_refutes
    from interface.routes import chat_reply_repair

    assert "current_turn_evidence_custody()" in inspect.getsource(what_her_record_refutes.sentences_her_record_refutes)
    assert "_through_the_record" in inspect.getsource(chat._stabilize_user_facing_reply)
    assert "_correct_unevidenced_action_claims" in inspect.getsource(chat_reply_repair._through_the_record)
    assert "sentences_her_record_refutes" in inspect.getsource(chat_reply_repair._through_the_record_off_the_loop)



def test_nested_uncertainty_cannot_be_projected_as_a_verified_desktop_effect():
    from core.epistemics.turn_effects import receipt_verifies_effect, step_effect_custody
    from interface.routes.chat_desktop_objective import _verified_desktop_task_result

    step = {"action": "create_folder", "ok": True, "effect_verified": True, "effect_evidence": "folder seen",
            "result": {"verification": "unknown:effect_requires_reconciliation", "input_dispatched": True}}
    assert not receipt_verifies_effect(step, adapter_output=True)
    projected = step_effect_custody(step)
    assert projected["verification"] == "unconfirmed" and not projected["effect_observed"]
    result = {"ok": True, "steps_requested": 1, "steps_completed": 1, "receipts": [step]}
    assert _verified_desktop_task_result(result) == (False, "effect_requires_reconciliation")



def test_a_success_flag_without_an_observation_leaves_the_effect_open():
    from core.epistemics.turn_effects import step_effect_custody

    receipt = {"action": "write_text_file", "ok": True, "result": {"path": "/tmp/x"},
               "effect_evidence": "file exists"}
    with bind_turn(TurnOutcome("bare-success", origin="test")) as outcome:
        assert record_verified_effects([receipt]) == 0
        assert not turn_has_verified_effect()
        assert render_effect_claims([receipt]) == ""
        assert step_effect_custody(receipt)["verification"] == "unconfirmed"
        assert outcome.finalize(subsystem="test").status is OutcomeStatus.UNKNOWN



def test_step_identity_distinguishes_separate_operations_with_the_same_index():
    with bind_turn(TurnOutcome("two-operations", origin="test")):
        step = {"action": "write_text_file", "ok": True, "effect_verified": True, "index": 0,
                "effect_evidence": "file exists"}
        record_verified_effects([{**step, "durable_receipt_id": "receipt-a"}])
        record_verified_effects([{**step, "durable_receipt_id": "receipt-b"}])
        assert turn_effect_evidence()["verified_effects"] == 2
        record_verified_effects([{**step, "durable_receipt_id": "receipt-b"}])
        assert turn_effect_evidence()["verified_effects"] == 2
