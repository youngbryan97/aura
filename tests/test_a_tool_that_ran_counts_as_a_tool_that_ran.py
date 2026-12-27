"""A tool receipt on any lane must reach the guard that reads the turn ledger.

Two stores hold the same fact. `record_tool_receipt` writes turn evidence
custody; the honesty guards read the turn EFFECT ledger. Only
`record_verified_effects` wrote both, and it has exactly one caller — the
desktop-task lane — so a tool run on any other lane left the effect ledger
empty and the guard concluded nothing had happened.

LIVE 2026-09-07: asked to compute a sum by actually running code, `code_repl`
was dispatched from the conversational lane, completed in 521ms, and the answer
was right. The reply was served with a correction appended saying to treat it
as not done. She had done it, said so truthfully, and was contradicted by a
guard that had never been told.
"""

from __future__ import annotations

import pytest

from core.conversation.surface_disposition import record_tool_receipt
from core.epistemics.turn_effects import turn_has_verified_effect
from core.conversation.turn_evidence_custody import (
    bind_turn_evidence_custody,
    current_turn_evidence_custody,
)
from core.runtime.turn_outcome import TurnOutcome, bind_turn, current_turn


@pytest.fixture
def bound_turn():
    with bind_turn(TurnOutcome(turn_id="test-turn")) as outcome:
        yield outcome


@pytest.fixture
def admitted_custody():
    with bind_turn_evidence_custody(session_id="test-session", turn_id="test-turn"):
        assert current_turn_evidence_custody() is not None
        yield


def test_an_observed_tool_effect_reaches_the_turn_ledger(bound_turn, admitted_custody):
    recorded = record_tool_receipt(
        "code_repl",
        ok=True,
        action="run_code",
        object_ref="sum(range(1,101))",
        effect_observed=True,
        verification="postcondition_verified",
        evidence="stdout: 5050",
    )
    assert recorded is True
    assert turn_has_verified_effect() is True, (
        "a tool that ran, on a lane that is not desktop_task, still did not "
        "count as having run"
    )


def test_a_tool_that_only_returned_success_is_not_observed(bound_turn, admitted_custody):
    """Asserted is not observed, which is what makes a false claim catchable."""
    record_tool_receipt(
        "web_search",
        ok=True,
        action="search",
        effect_observed=False,
        evidence="returned rows",
    )
    assert turn_has_verified_effect() is False


def test_the_desktop_lane_does_not_record_the_same_effect_twice(bound_turn, admitted_custody):
    from core.epistemics.turn_effects import record_verified_effects, turn_effect_evidence

    record_verified_effects(
        [{"action": "write_file", "ok": True, "effect_verified": True, "effect_evidence": "file exists"}],
        lane="desktop_task",
    )
    evidence = turn_effect_evidence()
    names = [str(item) for item in (evidence.get("effects") or evidence.get("names") or [])]
    duplicated = [name for name in names if name.startswith("tool:")]
    assert not duplicated, f"the same effect landed twice: {names}"


def test_nothing_is_recorded_without_a_bound_turn(admitted_custody):
    """A background tick has no user-facing reply to keep honest."""
    assert current_turn() is None
    assert record_tool_receipt("code_repl", ok=True, action="run_code") is True
    assert turn_has_verified_effect() is False


def test_evidence_from_a_different_admitted_exchange_cannot_confirm_this_outcome(bound_turn):
    from core.conversation.surface_disposition import turn_tool_receipts
    from core.epistemics.turn_effects import record_verified_effects

    with bind_turn_evidence_custody(session_id="other-session", turn_id="other-turn"):
        assert record_tool_receipt("code_repl", ok=True, effect_observed=True)
        assert record_verified_effects([{"action": "open_app", "ok": True, "effect_verified": True}]) == 0
        assert len(turn_tool_receipts()) == 2
    assert not bound_turn.effects()


def test_a_refused_custody_write_cannot_confirm_an_effect(bound_turn, admitted_custody, monkeypatch):
    from core.epistemics.turn_effects import record_verified_effects

    custody = current_turn_evidence_custody()
    monkeypatch.setattr(custody, "append_receipt", lambda _row: False)
    assert not record_tool_receipt("code_repl", ok=True, effect_observed=True)
    assert record_verified_effects([{"action": "open_app", "ok": True, "effect_verified": True}]) == 0
    assert not bound_turn.effects()


@pytest.mark.asyncio
async def test_distinct_desktop_steps_keep_their_identity_when_persistence_fails(
    bound_turn, admitted_custody, monkeypatch,
):
    from core.conversation.surface_disposition import turn_tool_receipts
    from core.runtime import receipts
    from core.skills import desktop_task

    def unavailable():
        raise OSError("offline receipt store")

    monkeypatch.setattr(receipts, "get_receipt_store", unavailable)
    monkeypatch.setattr(desktop_task, "record_degradation", lambda *_args, **_kwargs: None)
    step = {"action": "open_app", "index": 0, "ok": True, "effect_verified": True}
    first, second = dict(step), dict(step)
    for measurement in (first, second, second):
        await desktop_task.DesktopTaskSkill._emit_durable_step_receipt(
            measurement, objective="observe the window", planner="declared procedure",
        )

    admitted = turn_tool_receipts()
    assert len(admitted) == 2
    assert admitted[0]["dispatch_id"] != admitted[1]["dispatch_id"]
    assert (admitted[0]["dispatch_id"], admitted[1]["dispatch_id"]) == (first["dispatch_id"], second["dispatch_id"])
    assert all("durable_receipt_id" not in measurement for measurement in (first, second))
    assert len(bound_turn.effects()) == 2


@pytest.mark.asyncio
async def test_real_dispatch_identity_keeps_distinct_results_in_the_same_turn(bound_turn, admitted_custody):
    from core.conversation.surface_disposition import bounded_turn_tool_receipts
    from core.transparency.dev_mode import DevMode

    observer = DevMode()
    first = await observer.record_tool_execution("assemble", {"target": "left"})
    second = await observer.record_tool_execution("assemble", {"target": "right"})
    checked = {"ok": True, "effect_verified": True, "evidence": "joined"}
    await observer.complete_tool_execution(first, checked)
    await observer.complete_tool_execution(first, checked)
    await observer.complete_tool_execution(second, {"ok": False, "error": "jammed"})
    effects = {claim.name.rsplit(":", 1)[-1]: claim for claim in bound_turn.effects()}
    assert set(effects) == {first.dispatch_id, second.dispatch_id}
    assert effects[first.dispatch_id].is_confirmed and not effects[second.dispatch_id].is_confirmed
    receipts = bounded_turn_tool_receipts()
    assert [(row["dispatch_id"], row["object_ref"]) for row in receipts] == [
        (first.dispatch_id, "left"), (second.dispatch_id, "right"),
    ]
    bound_turn.mark_served("The left join verified. The right join jammed.")
    assert bound_turn.finalize().status.value == "partially_succeeded"


def test_identical_operations_are_distinct_when_the_execution_ids_differ(bound_turn, admitted_custody):
    from core.conversation.surface_disposition import turn_tool_receipts

    for identity in ("first", "first", "second"):
        assert record_tool_receipt("read", action="inspect", ok=True, effect_observed=True, dispatch_id=identity)
    assert [r["dispatch_id"] for r in turn_tool_receipts()] == ["first", "second"]
    assert bound_turn.finalize().requested_effects == ("inspect", "inspect")


@pytest.mark.asyncio
async def test_step_summaries_only_replace_their_own_dispatches(bound_turn, admitted_custody):
    from core.conversation.surface_disposition import turn_tool_receipts, what_she_did_this_turn
    from core.epistemics.what_her_record_refutes import lines_of_the_turn
    from core.transparency.dev_mode import DevMode

    mode = DevMode()
    assert record_tool_receipt(
        "desktop_task", action="write_text_file", object_ref="/tmp/record.txt", ok=True,
        effect_observed=True, evidence="observed the draft", dispatch_id="draft-first",
    )
    first = await mode.record_tool_execution("desktop_task", {})
    await mode.complete_tool_execution(first, {
        "ok": True, "receipts": [{"dispatch_id": "draft-first", "ok": True, "effect_verified": True}],
    })
    other = await mode.record_tool_execution("desktop_task", {})
    await mode.complete_tool_execution(other, {"ok": False, "error": "A second dispatch could not reach its window"})
    transcript = what_she_did_this_turn()
    assert "done: observed the draft" in transcript
    assert "failed: A second dispatch could not reach its window" in transcript
    assert transcript.count("- desktop_task") == 2

    assert record_tool_receipt(
        "desktop_task", action="write_text_file", object_ref="/tmp/record.txt", ok=True,
        effect_observed=True, evidence="observed the draft", dispatch_id="draft-second",
    )
    claims = lines_of_the_turn(turn_tool_receipts(), act_of=lambda action: "wrote a file" if action == "write_text_file" else "")
    assert [line.dispatch_id for line in claims if line.acted_on] == ["draft-first", "draft-second"]


@pytest.mark.asyncio
async def test_an_unobserved_child_cannot_verify_its_parent_effect(bound_turn, admitted_custody):
    from core.conversation.surface_disposition import turn_tool_receipts
    from core.transparency.dev_mode import DevMode

    mode = DevMode()
    trace = await mode.record_tool_execution("desktop_task", {})
    await mode.complete_tool_execution(trace, {
        "ok": True, "effect_verified": True,
        "receipts": [{"dispatch_id": "unobserved", "ok": True, "effect_verified": True,
                      "result": {"input_dispatched": False}}],
    })
    summary, = turn_tool_receipts()
    assert summary["dispatch_id"] == trace.dispatch_id and summary["effect_observed"] is False
    assert not turn_has_verified_effect()
