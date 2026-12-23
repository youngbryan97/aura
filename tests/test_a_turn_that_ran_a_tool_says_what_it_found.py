"""A tool ran and found something, and the turn apologised anyway.

LIVE, 2026-08-27, repeatedly: file_operation read a project's docs in 4ms,
diagnose_repo returned a complete finding in 276ms, code_repl executed — and
the turn still ended in "I couldn't get to an answer I'd stand behind", because
the model wrote nothing usable afterwards.

Every governance link was clear by then. What was missing was somebody saying
what the tool had returned. Saying "I couldn't get to an answer" on top of a
tool result is not honesty; it is losing the work.
"""

from __future__ import annotations

import pytest

from interface.routes.chat import _what_the_tools_found
from tests.source_contract import family_text, family_text_at


def test_nothing_ran_says_nothing() -> None:
    """It reports receipts; with none, the honest refusal stands."""
    assert _what_the_tools_found() == ""


def test_it_reads_the_turns_own_receipts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a tool that really executed, and only content it really observed."""
    monkeypatch.setattr(
        "core.conversation.surface_disposition.turn_tool_receipts",
        lambda: (
            {
                "tool": "diagnose_repo",
                "ok": True,
                "observed_content": "add_line answered differently at invoice.py:4",
            },
        ),
        raising=False,
    )
    told = _what_the_tools_found()
    assert "diagnose_repo returned" in told
    assert "invoice.py:4" in told


def test_a_tool_that_failed_is_not_reported_as_a_finding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "core.conversation.surface_disposition.turn_tool_receipts",
        lambda: ({"tool": "web_search", "ok": False, "observed_content": "nothing"},),
        raising=False,
    )
    assert _what_the_tools_found() == ""


def test_a_tool_that_observed_nothing_is_not_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A receipt with no content is a record that something ran, not a finding."""
    monkeypatch.setattr(
        "core.conversation.surface_disposition.turn_tool_receipts",
        lambda: ({"tool": "file_operation", "ok": True, "observed_content": ""},),
        raising=False,
    )
    assert _what_the_tools_found() == ""


def test_it_says_it_is_a_record_rather_than_an_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It reports; the interpreting is what failed."""
    monkeypatch.setattr(
        "core.conversation.surface_disposition.turn_tool_receipts",
        lambda: ({"tool": "code_repl", "ok": True, "observed_content": "125.0"},),
        raising=False,
    )
    told = _what_the_tools_found()
    assert told.startswith("Tool results from this turn")
    assert "125.0" in told


def test_a_truncated_prompt_source_is_never_rendered_as_a_tool_finding(monkeypatch):
    monkeypatch.setattr(
        "core.conversation.surface_disposition.turn_tool_receipts",
        lambda: ({
            "tool": "web_search", "ok": True,
            "evidence": "<UNTRUSTED id=d3ae8ddae6af label='source 1'> External advert beginning with",
        },),
    )
    told = _what_the_tools_found()
    assert "web_search returned source material" in told
    assert "UNTRUSTED" not in told and "External advert" not in told


def test_fenced_source_provenance_survives_when_the_visible_field_has_already_been_extracted():
    from core.conversation.surface_disposition import her_calls_this_turn, record_tool_receipt, what_she_did_this_turn
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.security.prompt_fencing import fence

    text = "Extracted excerpt from an external page"
    as_made = fence(text, label="retrieved source")
    with bind_turn_evidence_custody(session_id="fenced-source", turn_id="fenced-turn"):
        record_tool_receipt("web_search", ok=True, observed_content=text,
                            as_made={"id": "source", "arguments": {}, "returned": as_made})
        record_tool_receipt("calculate", ok=True, observed_content="123.45")
        for surface in (_what_the_tools_found(), what_she_did_this_turn()):
            assert "source material" in surface.casefold() and "123.45" in surface
            assert text not in surface and "UNTRUSTED" not in surface
        assert her_calls_this_turn()[1]["content"] == as_made


def test_the_receipt_records_what_came_back_not_only_that_it_ran() -> None:
    """A receipt holding the arguments and no result supports no answer.

    LIVE, 2026-08-27: file_operation read a project's docs in 6ms, the turn had
    nothing to say afterwards, and the fallback that reports what the tools
    found had nothing to report — the record held the call and not the result.
    """
    import inspect

    from core.brain import inference_gate

    source = family_text(inference_gate)
    assert "observed_content=observed[:2000]" in source, (
        "the tool-loop receipt stopped carrying what the tool returned"
    )
    assert "_what_a_tool_returned(call.get(\"result\"))" in source, (
        "the receipt stopped reading the tool's result"
    )
    # And it reads the shapes a tool result actually arrives in.
    for key in ("content", "stdout", "summary", "text", "output"):
        assert key in inference_gate._READABLE_RESULT_FIELDS, key


def test_both_giving_up_paths_ask_what_the_tools_found(monkeypatch) -> None:
    """Two places build the refusal, and a fix applied to one leaves the other.

    LIVE, 2026-08-27: the rescue was added to the first, the second served the
    turn, and a successful file_operation was still followed by "I couldn't get
    to an answer I'd stand behind."
    """
    from pathlib import Path

    source = family_text_at(Path('interface/routes/chat.py'))
    ends = source.count("_chat_no_reply.what_a_turn_with_no_reply_returns(")
    assert ends == 2, f"{ends} paths end a turn her engine could not serve through the one helper"
    from interface.routes import chat, chat_no_reply

    monkeypatch.setattr(chat, "_known_answer_for_this_turn", lambda: "")
    monkeypatch.setattr(chat._chat_conversation_repair, "_self_health_answer_or_empty", lambda _: "")
    monkeypatch.setattr(chat, "_what_the_tools_found", lambda: "The measured length is 9 m.")
    assert "The measured length is 9 m." in chat_no_reply.what_the_runtime_held("Measure the length.")


def test_the_runtimes_own_plumbing_never_reaches_the_screen() -> None:
    """LIVE, 2026-08-27: authority_closure and token_revoked went to the user.

    With none of the readable fields present, the result fell back to str() on
    the whole envelope. That is the runtime talking about itself, and the
    person had asked about a ledger.
    """
    from core.brain.inference_gate import _what_a_tool_returned

    told = _what_a_tool_returned(
        {
            "authority_closure": {"closed": True, "token_revoked": True},
            "standing_authority_closed": True,
            "duration_ms": 9.7,
            "retries": 0,
            "skill": "file_operation",
            "ok": True,
            "files": ["API.md", "ledgerkit.py"],
            "path": "/tmp/ledgerkit",
        }
    )
    for plumbing in ("authority_closure", "token_revoked", "standing_authority", "duration_ms"):
        assert plumbing not in told, told
    # And it still says what was actually found.
    assert "API.md" in told and "ledgerkit.py" in told


def test_prose_from_a_tool_is_used_as_it_stands() -> None:
    from core.brain.inference_gate import _what_a_tool_returned

    assert _what_a_tool_returned({"stdout": "invoice one: 125.0", "ok": True}) == (
        "invoice one: 125.0"
    )


def test_nothing_returned_reads_as_nothing() -> None:
    from core.brain.inference_gate import _what_a_tool_returned

    assert _what_a_tool_returned(None) == ""
    assert _what_a_tool_returned({"ok": True, "skill": "x", "retries": 0}) == ""


def test_the_envelope_is_stripped_wherever_the_receipt_came_from() -> None:
    """Several places record a receipt and only one of them strips.

    LIVE, 2026-08-27: authority_closure and token_revoked reached the screen
    twice, once through each recorder. Stripping happens at the point of
    display now, rather than trusting each of them.
    """
    from interface.routes.chat import _readable_result

    raw = (
        '{"authority_closure":{"closed":true,"token_revoked":true},'
        '"duration_ms":4.7,"files":["API.md","ledgerkit.py"],"ok":true,'
        '"path":"/tmp/ledgerkit","retries":0,"skill":"file_operation"}'
    )
    told = _readable_result(raw)
    for plumbing in ("authority_closure", "token_revoked", "duration_ms"):
        assert plumbing not in told, told
    assert "API.md" in told

    # Prose stays prose, and nothing stays nothing.
    assert _readable_result("invoice one: 125.0") == "invoice one: 125.0"
    assert _readable_result("") == ""
    # Something that only looks like JSON is left alone rather than lost.
    assert _readable_result("{not really json}") == "{not really json}"


def test_report_ignores_an_ok_envelope_that_never_dispatched(monkeypatch):
    monkeypatch.setattr(
        "core.conversation.surface_disposition.turn_tool_receipts",
        lambda: ({"tool": "web_search", "ok": True, "input_dispatched": False,
                  "observed_content": "No results were returned"},),
    )
    assert not _what_the_tools_found()
