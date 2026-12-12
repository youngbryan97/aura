from core.conversation.engine import CONTEXT_HISTORY_MAX_MESSAGES, ConversationContext
from core.conversation.unified_transcript import UnifiedTranscript, _MAX_HISTORY_DEFAULT
from core.memory.conversation_persistence import MAX_HISTORY_IN_MEMORY, MAX_SESSIONS_ON_DISK


def test_conversation_retention_defaults_exceed_legacy_caps() -> None:
    assert _MAX_HISTORY_DEFAULT >= 500
    assert CONTEXT_HISTORY_MAX_MESSAGES >= 250
    assert MAX_HISTORY_IN_MEMORY >= 500
    assert MAX_SESSIONS_ON_DISK >= 200


def test_unified_transcript_retains_more_than_legacy_window() -> None:
    transcript = UnifiedTranscript()

    for idx in range(120):
        transcript.add("user", f"message {idx}")

    assert transcript.get_entry_count() == 120
    assert transcript.get_context_window(5)[-1].content == "message 119"
    assert transcript.get_summary()["max_history"] >= 500


def test_unified_transcript_regeneration_is_exchange_scoped_cas() -> None:
    transcript = UnifiedTranscript()
    transcript.add_text_output(
        "Original answer",
        conversation_id="session-a",
        metadata={"exchange_id": "exchange-a"},
    )
    transcript.add_text_output(
        "Newer answer",
        conversation_id="session-a",
        metadata={"exchange_id": "exchange-b"},
    )

    assert transcript.replace_aura_reply(
        exchange_id="exchange-a",
        expected_content="Original answer",
        replacement_content="Replacement answer",
        revision=2,
        conversation_id="session-a",
    )
    assert not transcript.replace_aura_reply(
        exchange_id="exchange-a",
        expected_content="Original answer",
        replacement_content="Stale overwrite",
        revision=3,
        conversation_id="session-a",
    )

    entries = transcript.entries_for_conversation("session-a")
    assert [entry.content for entry in entries] == [
        "Replacement answer",
        "Newer answer",
    ]
    assert entries[0].metadata["regenerated"] is True
    assert entries[0].metadata["revision"] == 2


def test_unified_transcript_rejects_a_stale_revision_even_when_the_old_text_returns() -> None:
    import hashlib

    transcript = UnifiedTranscript()
    transcript.add_text_output("Original", conversation_id="session", metadata={"exchange_id": "exchange"})
    scope = {"exchange_id": "exchange", "conversation_id": "session"}
    original = hashlib.sha256(b"Original").hexdigest()
    replacement = hashlib.sha256(b"Replacement").hexdigest()
    assert transcript.replace_aura_reply(
        **scope, expected_content="", expected_content_sha256=original, replacement_content="Replacement", revision=2,
    )
    assert transcript.replace_aura_reply(
        **scope, expected_content="", expected_content_sha256=replacement, replacement_content="Original", revision=3,
    )
    assert not transcript.replace_aura_reply(
        **scope, expected_content="", expected_content_sha256=original, replacement_content="Replacement", revision=2,
    )
    entry, = transcript.entries_for_conversation("session")
    assert entry.content == "Original" and entry.metadata["revision"] == 3


def test_conversation_context_retains_more_than_old_rolling_window() -> None:
    context = ConversationContext("retention-test")

    for idx in range(120):
        context.add_message("user", f"turn {idx}")

    assert len(context.history) == 120
    assert context.history[0].content == "turn 0"
    assert context.history[-1].content == "turn 119"
