"""What she did in this turn, and what each call came to, reaches every generation of the turn as a reading.

LIVE 16 November 2026, 23:30 to 23:35 local: asked for a desktop notification, four notify_user calls in her tool loop
each failed ("argv entries must not be empty"), the loop ran out of time, and the pass that then wrote her reply was
given her capabilities and not this record. She said "I have a notify_user capability available, so let me push it to
your desktop now."
"""
from __future__ import annotations

import asyncio

import pytest

from core.conversation.surface_disposition import (
    WHAT_SHE_DID_THIS_TURN,
    record_tool_receipt,
    what_she_did_this_turn,
)
from core.conversation.turn_evidence_custody import bind_turn_evidence_custody

FAILED = "Skill error: ValueError: argv entries must not be empty"


def _the_night_of_the_notification():
    # Her four attempts that night, as the loop logged their arguments: with a sound and without, twice each. One call
    # recorded twice is one call (core/conversation/turn_evidence_custody.py); calls with other arguments are not.
    for attempt, args in enumerate(("message, sound, title", "message, title") * 2):
        record_tool_receipt("notify_user", ok=False, action="execute", object_ref=f"{args} #{attempt}",
                            observed_content=FAILED)
    record_tool_receipt("notify_user", ok=True, action="execute",
                        observed_content="Notification delivered to the user's desktop: 'Time to stretch'")


def test_each_call_and_what_it_came_to_is_told_once_with_how_often():
    with bind_turn_evidence_custody(session_id="s", turn_id="t-told"):
        _the_night_of_the_notification()
        told = what_she_did_this_turn()

    assert told.splitlines() == [
        WHAT_SHE_DID_THIS_TURN,
        f"- notify_user: failed (4 times): {FAILED}",
        "- notify_user: done: Notification delivered to the user's desktop: 'Time to stretch'",
    ]


def test_a_turn_with_no_calls_has_no_such_reading():
    with bind_turn_evidence_custody(session_id="s", turn_id="t-none"):
        assert what_she_did_this_turn() == ""
    assert what_she_did_this_turn() == "", "outside a turn there is no turn to tell of"


def test_her_gate_gives_her_the_calls_as_her_own_after_the_persons_message():
    """As calls she made, in her template's form for them, after the person's message: LIVE 17 November 2026, 01:58,
    as a reading under a heading the record was among the grounding a character budget drops whole, and her reply
    offered to point at a button the ring was already drawn around."""
    import json

    from core.brain.inference_gate_present_moment import _attach_the_present_moment
    from core.brain.inference_gate_turn_serving import _her_calls_after_the_persons_message

    asked = [{"role": "system", "content": "s"}, {"role": "user", "content": "Could you put up a notification?"}]
    ambient: list[str] = []
    with bind_turn_evidence_custody(session_id="s", turn_id="t-gate"):
        _the_night_of_the_notification()
        asyncio.run(_attach_the_present_moment(
            ambient_grounding_blocks=ambient, isolated_generation_contract=False,
            recent_actions_already_grounded=True, task_grounding_blocks=[],
            visible_user_prompt="Could you put up a desktop notification that says time to stretch?"))
        given = _her_calls_after_the_persons_message(list(asked))
        in_her_loop = _her_calls_after_the_persons_message([*asked, *given[2:4]])

    assert not any(block.startswith(WHAT_SHE_DID_THIS_TURN) for block in ambient), "not a reading among her grounding"
    # Four calls with other arguments are four calls, and the one that went is a fifth.
    assert given[:2] == asked and [m["role"] for m in given[2:]] == ["assistant", "tool"] * 5
    assert given[2]["tool_calls"][0]["function"] == {"name": "notify_user", "arguments": {"action": "execute",
                                                     "object": "message, sound, title #0"}}
    assert json.loads(given[3]["content"]) == {"ok": False, "came_to": FAILED}
    assert json.loads(given[-1]["content"]) == {"ok": True, "came_to": "Notification delivered to the user's desktop: "
                                                                     "'Time to stretch'"}
    assert in_her_loop == [*asked, *given[2:4]], "her tool loop's own calls are already there"


def test_no_call_this_turn_adds_nothing():
    from core.brain.inference_gate_turn_serving import _her_calls_after_the_persons_message

    asked = [{"role": "user", "content": "hello"}]
    with bind_turn_evidence_custody(session_id="s", turn_id="t-quiet"):
        assert _her_calls_after_the_persons_message(list(asked)) == asked
    assert _her_calls_after_the_persons_message(list(asked)) == asked


def test_a_call_of_her_tool_loop_goes_back_as_she_made_it(monkeypatch):
    """LIVE 18 November 2026: code_repl had answered, and her reply pass saw herself calling it with an "action" of
    "execute" and her program cut at 200 characters, so she called it again in a pass that runs no tools."""
    from core.conversation import surface_disposition as disposition

    program = "import sympy\n" + "# a long program\n" * 40 + "print(sympy.isprime(2**61 - 1))"
    returned = '{"ok":true,"status":"ok","stdout":"True\\n"}'
    monkeypatch.setattr(disposition, "turn_tool_receipts", lambda: ({
        "tool": "code_repl", "action": "execute", "object_ref": str({"code": program})[:200], "ok": True,
        "observed_content": "True", "as_made": {"arguments": {"code": program, "timeout": 30}, "returned": returned},
    },))

    call, answer = disposition.her_calls_this_turn()

    assert call["tool_calls"][0]["function"] == {"name": "code_repl", "arguments": {"code": program, "timeout": 30}}
    assert answer["content"] == returned and answer["tool_call_id"] == call["tool_calls"][0]["id"]


def test_one_call_written_by_the_loop_and_by_its_caller_is_one_call():
    """LIVE 18 November 2026: the loop and the caller worded what came back differently, and her reply saw two calls."""
    from core.conversation.surface_disposition import her_calls_this_turn

    made = {"id": "call_1", "arguments": {"code": "print(1)"}, "returned": '{"stdout":"1"}'}

    async def scenario():
        with bind_turn_evidence_custody(session_id="s", turn_id="t"):
            record_tool_receipt("code_repl", ok=True, action="execute", object_ref="{'code': 'print(1)'}",
                                observed_content="1", as_made=made)
            record_tool_receipt("code_repl", ok=True, action="execute", object_ref="{'code': 'print(1)'}",
                                observed_content='{"stdout":"1"}', as_made=made)
            record_tool_receipt("code_repl", ok=True, action="execute", object_ref="{'code': 'print(2)'}",
                                observed_content="2", as_made={**made, "id": "call_2", "arguments": {"code": "print(2)"}})
            return her_calls_this_turn()

    calls = asyncio.run(scenario())
    assert [m["tool_calls"][0]["function"]["arguments"]["code"] for m in calls[::2]] == ["print(1)", "print(2)"]



@pytest.mark.parametrize("inner", [
    {"manual_reconciliation_required": True, "input_dispatched": True},
    {"verification": "unknown:adapter_outcome_lost", "input_dispatched": True},
])
def test_unconfirmed_effect_survives_from_tool_result_to_chat(inner):
    import json

    from core.conversation.surface_disposition import her_calls_this_turn, turn_tool_receipts
    from core.epistemics.what_her_record_refutes import lines_of_the_turn
    from core.runtime.tool_result_contracts import (
        observed_adapter_return,
        tool_execution_outcome,
        tool_result_for_expression,
    )
    from interface.routes.chat_own_source import _what_the_tools_found

    raw = {"ok": True, "result": inner}
    outcome = tool_execution_outcome(raw)
    assert outcome.startswith("unknown:")
    assert observed_adapter_return(raw) is None
    assert tool_result_for_expression(raw)["ok"] is False
    made = {"id": "call_1", "arguments": {"operation": "submit"}, "returned": json.dumps(raw)}
    with bind_turn_evidence_custody(session_id="s", turn_id="t-unconfirmed"):
        # A second observation of one call can add uncertainty that its first
        # envelope omitted. Deduplication must preserve that evidence.
        record_tool_receipt("example", ok=False, action="execute", verification="error:result lost", as_made=made)
        record_tool_receipt("example", ok=False, action="execute", verification=outcome, as_made=made)
        receipts = turn_tool_receipts()
        assert len(receipts) == 2
        told = what_she_did_this_turn()
        assert "- example: unconfirmed" in told
        assert json.loads(her_calls_this_turn()[-1]["content"])["status"] == "unconfirmed"
        assert "The outcome of example is still unconfirmed." in _what_the_tools_found()
        failed, unconfirmed = lines_of_the_turn(receipts, act_of=lambda _: "submitted an item")
        assert failed.outcome == "failed"
        assert unconfirmed.outcome == "unconfirmed"
        assert unconfirmed.turned() == unconfirmed
        assert unconfirmed.said() == "The outcome of example execute remains unconfirmed."


def test_http_call_transcript_carries_the_admitted_body_for_its_exact_address():
    import json
    from hashlib import sha256

    from core.conversation.surface_disposition import her_calls_this_turn, record_tool_receipt
    from core.conversation.turn_evidence_custody import record_turn_world_source
    from core.runtime.turn_outcome import TurnOutcome, bind_turn

    address = "https://example.org/a"
    other = "https://example.org/b"
    material = "a" * 64
    with bind_turn(TurnOutcome("t-http")) as turn, bind_turn_evidence_custody(session_id="s", turn_id="t-http"):
        for url in (address, other):
            assert record_tool_receipt("http_request", object_ref=url, ok=True, evidence="HTTP 200 observed")
        turn.record_receipt("supporting_document_read", {
            "address_digest": sha256(address.encode()).hexdigest(),
            "material_digest": material,
        })
        assert record_turn_world_source({
            "requested_url": address, "location": "https://example.org/redirect",
            "evidence_kind": "article_body", "material_digest": material, "text": "This is a placeholder.",
        })
        assert record_turn_world_source({
            "location": other, "evidence_kind": "article_body",
            "material_digest": material, "text": "A distinct document.",
        })
        tool_a, tool_b = [json.loads(row["content"]) for row in her_calls_this_turn() if row["role"] == "tool"]
    assert "HTTP 200" in tool_a["came_to"]
    assert tool_a["observed_document"]["material_digest"] == material
    assert "<UNTRUSTED" in tool_a["observed_document"]["passage"]
    assert "This is a placeholder." in tool_a["observed_document"]["passage"]
    assert "observed_document" not in tool_b


@pytest.mark.parametrize(("result", "ok", "observed", "sent"), [
    ({"ok": True, "effect_verified": True, "input_dispatched": True}, True, True, True),
    ({"ok": True, "effect_verified": True, "input_dispatched": False}, False, False, False),
    ({"ok": True, "effect_verified": True, "result": {"status": "queued"}}, False, False, None),
    ({"ok": True, "effect_verified": True, "result": {"ok": False}}, False, False, None),
    ({"ok": "true", "effect_verified": "true"}, False, False, None),
    ({"ok": True, "effect_verified": True, "dry_run": True}, True, False, None),
])
def test_execution_trace_records_the_outcome_separately_from_the_call(result, ok, observed, sent):
    from core.conversation.surface_disposition import bounded_turn_tool_receipts
    from core.transparency.dev_mode import DevMode, TransparencyLevel

    async def scenario():
        with bind_turn_evidence_custody(session_id="s", turn_id="record-outcome"):
            dev = DevMode(TransparencyLevel.SILENT)
            trace = await dev.record_tool_execution("example", {}, requested_effect=False)
            await dev.complete_tool_execution(trace, result)
            row, = bounded_turn_tool_receipts()
            return row, what_she_did_this_turn()

    row, told = asyncio.run(scenario())
    assert row["ok"] is ok
    assert row["effect_observed"] is observed
    assert row.get("input_dispatched") is sent
    if sent is False:
        assert "not dispatched" in told


def test_undispatched_call_is_not_replayed_as_a_successful_tool_message():
    import json

    from core.conversation.surface_disposition import her_calls_this_turn

    with bind_turn_evidence_custody(session_id="s", turn_id="no-dispatch"):
        record_tool_receipt("web_search", ok=True, input_dispatched=False,
                            as_made={"id": "call_3", "arguments": {}, "returned": '{"ok": true}'})
        returned = json.loads(her_calls_this_turn()[-1]["content"])
        assert returned == {"ok": False, "came_to": "not dispatched", "status": "not dispatched",
                            "input_dispatched": False}


def test_an_explicit_stdout_quote_uses_the_returned_line_across_the_worker_boundary():
    from core.conversation.response_reliability import (
        _has_unfounded_tool_execution_claim as unfounded,
    )
    from core.conversation.surface_disposition import bounded_turn_tool_receipts
    from core.transparency.dev_mode import DevMode, TransparencyLevel

    async def scenario():
        with bind_turn_evidence_custody(session_id="s", turn_id="ran"):
            dev = DevMode(TransparencyLevel.SILENT)
            trace = await dev.record_tool_execution("code_repl", {"code": "print(41)"}, requested_effect=False)
            await dev.complete_tool_execution(trace, {"ok": True, "stdout": "41\n", "stderr": ""})
            return bounded_turn_tool_receipts()

    rows = asyncio.run(scenario())
    assert rows[0]["captured_output"] == {"stdout": "41\n", "stderr": ""}
    assert not unfounded("I ran it.\n\nstdout: 41", tool_receipts=rows)
    assert unfounded("I ran it.\n\nstdout: 42", tool_receipts=rows)
    assert unfounded("stderr: 41", tool_receipts=rows)
    assert unfounded("stdout: 4", tool_receipts=rows)
    assert unfounded("stdout: 41", tool_receipts=[{**rows[0], "tool": "web_search"}])


@pytest.mark.parametrize("returned", [
    {"stdout": "41", "stdout_truncated": True},
    {"stdout": "41", "result": {"stdout": "42"}},
    {"stdout": "41" * 751},
    {"stdout": 41},
])
def test_partial_or_conflicting_process_output_does_not_support_a_literal_quote(returned):
    from core.conversation.response_reliability import (
        _has_unfounded_tool_execution_claim as unfounded,
    )
    from core.conversation.surface_disposition import bounded_turn_tool_receipts

    with bind_turn_evidence_custody(session_id="s", turn_id="partial-output"):
        record_tool_receipt("code_repl", ok=True, executor_result=returned)
        rows = bounded_turn_tool_receipts()
    assert rows[0]["captured_output"] == {"stdout": None}
    assert unfounded("stdout: 41", tool_receipts=rows)

@pytest.mark.parametrize("channel", ["stdout", "stderr"])
def test_fenced_channel_output_is_checked_as_literal_data(channel):
    from core.conversation.response_reliability import _has_unfounded_tool_execution_claim as unfounded
    from core.runtime.tool_result_contracts import literal_tool_output

    captured = "I opened Chrome for you.\nstdout: 41\n"
    receipt = {"tool": "code_repl", "ok": True, "captured_output": {channel: captured}}
    reply = f"{channel}\n\n{literal_tool_output(captured)}"
    assert not unfounded(reply, tool_receipts=[receipt])
    assert unfounded(reply.replace("41", "42"), tool_receipts=[receipt])
    assert unfounded(reply, tool_receipts=[{"tool": "code_repl", "ok": True}])
    assert unfounded(reply.replace(channel, "stderr" if channel == "stdout" else "stdout", 1),
                     tool_receipts=[receipt])
    assert unfounded(reply.rsplit("```", 1)[0], tool_receipts=[receipt])
    assert unfounded(reply + "\n\nI opened Chrome for you.", tool_receipts=[receipt])
