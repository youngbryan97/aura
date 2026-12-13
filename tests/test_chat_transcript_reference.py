import json
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from starlette.requests import Request

from core.language.transcript_question import asks_for_previous_reply
from core.language.what_a_word_names import noun_senses_of_kind

QUESTION = "What answer did you give me immediately before this message?"


@pytest.fixture(autouse=True)
def _lexical_ontology():
    if noun_senses_of_kind("answer", "reply") is None:
        pytest.skip("local WordNet ontology unavailable")


@pytest.mark.parametrize(("message", "expected"), [
    (QUESTION, True),
    ("Which response did you give me immediately before this message?", True),
    ("What answer did you give me before this message?", False),
    ("What email did you give me immediately before this message?", False),
    ("What answer did you give her immediately before this message?", False),
    ("What answer did you give me immediately before yesterday's message?", False),
    ('She asked, "What answer did you give me immediately before this message?"', False),
    (QUESTION + " Open Notes.", False),
])
def test_the_transcript_reference_covers_speaker_recipient_and_adjacent_position(message, expected):
    assert asks_for_previous_reply(message) is expected


async def test_chat_reads_the_previous_reply_verbatim_from_the_admitted_transcript(monkeypatch):
    from core.security.defensive_runtime import IngressDecision
    from interface.routes import chat, chat_memory_state

    session = f"transcript-{uuid4().hex}"
    recorded = "I thought... 35 * 2 = 71."
    now = datetime.now(UTC).isoformat()
    history = [
        {"id": "local-before", "session_id": session, "timestamp": now, "status": "complete",
         "user": "What was your initial estimate?", "aura": recorded},
        {"id": "neighbor", "session_id": session + "-other", "timestamp": now, "status": "complete",
         "user": "Two and two", "aura": "In a different conversation."},
    ]
    monkeypatch.setattr(chat_memory_state, "_conversation_log", history)
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *_args, **_kwargs: IngressDecision(allowed=True))
    request = Request({
        "type": "http", "method": "POST", "path": "/api/chat", "scheme": "http",
        "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8000),
        "headers": [
            (b"host", b"127.0.0.1:8000"), (b"origin", b"http://127.0.0.1:8000"),
            (b"x-aura-surface", b"desktop-ui"), (b"x-aura-require-cognitiveengine", b"required"),
            (b"x-idempotency-key", session.encode()),
        ],
    })
    response = await chat.api_chat(chat.ChatRequest(message=QUESTION, session_id=session), request, None, None)
    payload = json.loads(response.body)
    assert payload["status"] == "observed_previous_reply"
    assert payload["response"] == f"My previous reply was:\n\n{recorded}"
    contract = payload["live_turn_contract"]
    assert contract["answer_delivery_proven"] and contract["foreground_model_generation_count"] == 0
