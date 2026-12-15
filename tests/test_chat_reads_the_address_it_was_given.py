"""A named address is read, not described.

LIVE, 2026-08-22, typed into the window: "I'm reading
https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7092803/ and I want a second
opinion. What was the primary endpoint..." The reply was "I can help you with
a structured approach to evaluating the study, but I won't have direct access
to the paper's content." Nothing was fetched. The grounding taken was "file
you were asked about" — the address had been handed to the filesystem reader.

The fetch exists and is wired into the kernel pipeline; chat is served by the
legacy one, where a named URL only suppressed the search. Naming an address
bought neither a search nor a read.
"""

from __future__ import annotations

import asyncio

import pytest

from interface.routes.chat import _collect_named_url_evidence


def test_no_address_means_nothing_to_read():
    assert asyncio.run(_collect_named_url_evidence("what is 2 + 2?")) is None


def test_evidence_readers_agree_on_literal_address_boundaries():
    from core.conversation.what_the_world_says import links_in
    from core.intent.opaque_spans import first_named_url

    url = "https://example.org/station"
    assert links_in(f"What status did {url} return? Did {url}?") == [url]
    assert first_named_url(f"What is the status code of {url}?") == links_in(
        f"What is the status code of {url}?",
    )[0]
    assert links_in(f"Read `{url}?` and {url}?") == [url + "?", url]


@pytest.mark.parametrize("message", [
    "Do a HEAD request on https://example.invalid/page",
    "PUT https://example.invalid/page with a 10 second timeout",
    "Should I use GET or HEAD on https://example.invalid/page?",
    "Do not visit https://example.invalid/page.",
    "I don't want you to read https://example.invalid/page.",
    "What headers does https://example.invalid/page report?",
    "What headers did https://example.invalid/page return?",
    "What headers does https://example.invalid/page return when it is healthy?",
])
def test_document_prefetch_cannot_replace_a_named_operation(monkeypatch, message):
    import interface.routes.chat as chat

    async def unexpected_read(*args, **kwargs):
        pytest.fail("Document prefetch tried to supply a different operation")

    monkeypatch.setattr(chat._chat_capability_inventory, "_execute_governed_live_skill", unexpected_read)
    evidence = asyncio.run(_collect_named_url_evidence(message))
    assert evidence["ok"] is False
    assert "requested operation" in evidence["error"]


def test_a_source_denial_is_attached_to_its_own_reference():
    from core.cognition.invoking_herself import document_read_arguments

    refused = "https://example.invalid/commentary"
    chosen = "https://example.org/report"
    said = f"Read {chosen}, but do not consult {refused}."
    assert document_read_arguments(said, refused) is None
    assert document_read_arguments(said, chosen) == {"url": chosen, "method": "GET"}
    assert document_read_arguments(f"I don't know the findings in {chosen}.", chosen) == {
        "url": chosen, "method": "GET",
    }


def test_the_address_is_read_and_carried(monkeypatch):
    seen = {}

    async def fake_skill(name, params, *, objective, extra_context):
        seen["skill"] = name
        seen["url"] = params.get("url")
        seen["route"] = extra_context.get("route")
        seen["scope"] = extra_context.get("effect_scope")
        seen["supports_reply"] = extra_context.get("supporting_evidence_read")
        return {"ok": True, "result": {"title": "A Study", "text": "The primary endpoint was X."}}

    import interface.routes.chat as chat

    monkeypatch.setattr(
        chat._chat_capability_inventory, "_execute_governed_live_skill", fake_skill
    )
    got = asyncio.run(
        _collect_named_url_evidence(
            "I'm reading https://example.invalid/study and want a second opinion."
        )
    )
    assert got is not None and got["ok"] is True
    assert got["url"] == "https://example.invalid/study"
    assert "primary endpoint was X" in got["text"]
    assert seen["skill"] == "http_request"
    assert seen["route"] == "chat.named_url_evidence"
    # Reading a page is a read.
    assert seen["scope"] == "read_only"
    assert seen["supports_reply"] is True


def test_a_page_that_cannot_be_read_says_so(monkeypatch):
    async def refuses(name, params, *, objective, extra_context):
        return {"ok": False, "error": "403 from the host"}

    import interface.routes.chat as chat

    monkeypatch.setattr(
        chat._chat_capability_inventory, "_execute_governed_live_skill", refuses
    )
    got = asyncio.run(_collect_named_url_evidence("read https://example.invalid/x please"))
    assert got is not None
    assert got["ok"] is False
    assert "403" in got["error"]


def test_an_empty_body_is_not_evidence(monkeypatch):
    async def empty(name, params, *, objective, extra_context):
        return {"ok": True, "result": {"text": "   "}}

    import interface.routes.chat as chat

    monkeypatch.setattr(chat._chat_capability_inventory, "_execute_governed_live_skill", empty)
    got = asyncio.run(_collect_named_url_evidence("read https://example.invalid/x"))
    assert got["ok"] is False
    assert "nothing readable" in got["error"]


@pytest.mark.asyncio
async def test_the_failed_language_lane_keeps_the_observed_transport_status(monkeypatch):
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat, chat_no_reply

    async def read(*_args, **_kwargs):
        return {"ok": False, "response_received": True, "status": 404, "error": "no page"}

    monkeypatch.setattr(chat._chat_capability_inventory, "_execute_governed_live_skill", read)
    said = "What does the document at https://example.org/record say?"
    with bind_turn(TurnOutcome()):
        evidence = await _collect_named_url_evidence(said)
        assert evidence["ok"] is False
        assert chat_no_reply.observed_source_status(said) == "The address you supplied returned HTTP 404."
        assert chat_no_reply.observed_source_status(said + " What else?") == ""
        response = await chat._the_lane_formed_no_reply(
            {}, status="conversation_unavailable", user_message=said,
        )
    assert b"returned HTTP 404" in response.body
    assert not chat_no_reply.observed_source_status(said)


@pytest.mark.asyncio
async def test_a_lane_failure_reports_source_progress_under_the_original_turn_only(monkeypatch):
    import json

    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody, record_turn_world_source
    from interface.routes import chat, chat_no_reply

    async def emit(*_args, **_kwargs):
        return None

    monkeypatch.setattr(chat, "_emit_chat_output_receipt", emit)
    question = "How does a bulb use stored energy?"
    with bind_turn_evidence_custody(session_id="plant-session", turn_id="source-1"):
        source = {
            "origin": "web", "location": "https://example.org/plant",
            "text": "<UNTRUSTED>External words for source analysis only.</UNTRUSTED>",
            "material_digest": "a" * 64,
        }
        assert record_turn_world_source(source)
        assert record_turn_world_source(source | {"location": "https://mirror.example.org/copy"})
        response = await chat._the_lane_formed_no_reply({}, status="conversation_unavailable", user_message=question)
        payload = json.loads(response.body)
        assert payload["response"] == "" and payload["said_by"] == "runtime"
        assert "gathered one source passage" in payload["notice"]
        assert "could not establish an answer" in payload["notice"]
        assert "External words" not in payload["notice"] and "UNTRUSTED" not in payload["notice"]
    with bind_turn_evidence_custody(session_id="plant-session", turn_id="source-2"):
        assert chat_no_reply.what_the_runtime_held(question) == ""


@pytest.mark.asyncio
async def test_transport_observations_belong_to_each_exact_address_in_the_exchange(monkeypatch):
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_no_reply, chat_turn_evidence

    first = "https://example.org/one"
    second = "https://example.org/two"
    said = f"Compare what {first} and {second} report."
    calls = []

    async def read(name, arguments, **_kwargs):
        address = arguments["url"]
        calls.append(address)
        status = 404 if address == first else 403
        return {"ok": False, "response_received": True, "status": status, "error": "unavailable"}

    monkeypatch.setattr(chat_turn_evidence._chat_capability_inventory, "_execute_governed_live_skill", read)
    with bind_turn(TurnOutcome()):
        await chat_turn_evidence._read_named_document(said, first)
        assert chat_no_reply.observed_source_status(said) == "One of the addresses you supplied returned HTTP 404."
        await chat_turn_evidence._read_named_document(said, second)
        await chat_turn_evidence._read_named_document(said, "https://example.org/unmentioned")
        assert chat_no_reply.observed_source_status(said) == "The addresses read for this turn returned HTTP 404, 403."
        assert not chat_no_reply.observed_source_status(said + " Please.")
    assert calls == [first, second]


@pytest.mark.asyncio
async def test_optional_read_respects_the_turn_clock_before_starting(monkeypatch):
    from core.runtime.the_turn_clock import close_the_turn_clock, open_a_turn_clock
    from interface.routes import chat

    async def unexpected_read(*args, **kwargs):
        pytest.fail("A supporting read spent the time reserved for the reply.")

    monkeypatch.setattr(chat._chat_capability_inventory, "_execute_governed_live_skill", unexpected_read)
    open_a_turn_clock(1.0)
    try:
        evidence = await _collect_named_url_evidence("https://example.org/report")
    finally:
        close_the_turn_clock()
    assert evidence["ok"] is False and "time available" in evidence["error"]


def test_the_turn_attaches_the_page_it_read():
    """The evidence has to reach the message, or the fetch is decorative."""
    from pathlib import Path

    source = Path("interface/routes/chat.py").read_text(encoding="utf-8")
    assert "named_url_evidence = await _collect_named_url_evidence(" in source
    assert "[PAGE THE USER NAMED]" in source
    assert "could not be read:" in source


def test_a_page_served_as_html_is_read_as_its_prose(monkeypatch):
    """LIVE 2026-10-03: her answer quoted '<span>help</span></a></li>' from the sidebar."""

    page = (
        "<html><body><nav><ul><li><a href='/'><span>Main page</span></a></li>"
        "<li><a href='/help'><span>help</span></a></li></ul></nav>"
        "<p>On March 10, 2026, Bam Adebayo scored 83 points for the Miami Heat in a 150 to 129 win.</p>"
        "<p>The performance is the second-highest single-game total in NBA history, behind Wilt Chamberlain.</p>"
        "</body></html>"
    )

    async def serves_html(name, params, *, objective, extra_context):
        return {"ok": True, "result": {"title": "Game", "body": page}}

    import interface.routes.chat as chat
    monkeypatch.setattr(chat._chat_capability_inventory, "_execute_governed_live_skill", serves_html)
    got = asyncio.run(_collect_named_url_evidence("https://en.wikipedia.org/wiki/Bam_Adebayo%27s_83-point_game"))
    assert got["ok"] is True
    assert "<span>" not in got["text"] and "scored 83 points" in got["text"]


@pytest.mark.asyncio
async def test_named_document_receipt_distinguishes_readable_body_and_transport(monkeypatch):
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_no_reply, chat_turn_evidence

    url = "https://example.org/report"
    question = f"Read {url} and tell me what it says."
    body = "This report lists four findings."

    async def read(*_args, **_kwargs):
        return {"ok": True, "response_received": True, "status": 200, "text": body}

    monkeypatch.setattr(chat_turn_evidence._chat_capability_inventory, "_execute_governed_live_skill", read)
    with bind_turn(TurnOutcome()) as turn:
        readback = await chat_turn_evidence._read_named_document(question, url)
        receipt, = [r["payload"] for r in turn.receipts() if r["kind"] == "supporting_document_read"]
        assert receipt["material_digest"] == readback["material_digest"]
        assert receipt["characters_kept"] == len(body)
        assert "HTTP 200. Aura read text from the response body." in chat_no_reply.observed_source_status(question)
        assert "four findings" not in str(receipt)
        assert chat_no_reply.observed_source_status(question + " Again.") == ""
