"""Streamed speech is checked against the requesting turn's admitted transcript."""

from concurrent.futures import Future
from types import SimpleNamespace

from core.brain.llm.reply_previews import ReplyPreviewDelivery, publish_owned_reply_preview
from core.conversation.turn_evidence_custody import (
    bind_turn_evidence_custody,
    record_turn_transcript,
)
from core.utils.injected_blocks import stamp_runtime_payload

_USER_WORDS = "I was relieved when the difficult rehearsal ended."
_REPLY_WORDS = "You were relieved when your difficult rehearsal ended."
_SAFE_PREFIX = "That was an important evening. "
_MISATTRIBUTED = _SAFE_PREFIX + f'I said "{_USER_WORDS}" '
_CORRECTED = _SAFE_PREFIX + f'You said "{_USER_WORDS}" '


async def test_only_the_requesting_turns_admitted_speech_controls_preview():
    spoken = []
    job = {
        "user_surface_validation_prompt": "What do you remember about our conversation?",
        # Model prompts may synthesize assistant-role messages. This cannot
        # override a delivered, authenticated exchange.
        "messages": [{"role": "assistant", "content": _USER_WORDS}],
    }
    channel = SimpleNamespace(publish_threadsafe=spoken.append)
    with bind_turn_evidence_custody(session_id="home", turn_id="first"):
        assert record_turn_transcript([stamp_runtime_payload({"user": _USER_WORDS, "aura": _REPLY_WORDS})])
        delivery = ReplyPreviewDelivery.for_current_turn(channel, job)

    pending = {"first": Future()}
    deliveries = {"first": delivery}
    frame = {"id": "first", "action": "generate", "status": "progress"}
    # The IPC listener runs independently of the original turn, possibly
    # while a new turn is admitted. It keeps the first turn's record.
    with bind_turn_evidence_custody(session_id="different", turn_id="second"):
        assert record_turn_transcript([stamp_runtime_payload({"user": "How are you?", "aura": _USER_WORDS})])
        for text in (_SAFE_PREFIX, _MISATTRIBUTED, _MISATTRIBUTED + "There was more. ", _CORRECTED):
            await publish_owned_reply_preview(pending, deliveries, dict(frame, reply_preview=text))

    assert spoken == [_SAFE_PREFIX, _CORRECTED[len(_SAFE_PREFIX):]]
    assert delivery.delivered == _CORRECTED


async def test_missing_admitted_transcript_never_fabricates_speaker_evidence_from_prompt():
    spoken = []
    job = {
        "user_surface_validation_prompt": "What do you remember?",
        "messages": [{"role": "user", "content": _USER_WORDS}],
        "user_surface_transcript_evidence": [{"role": "user", "content": _USER_WORDS}],
    }
    channel = SimpleNamespace(publish_threadsafe=spoken.append)
    delivery = ReplyPreviewDelivery.for_current_turn(channel, job)
    assert delivery.dialogue == ()
    await delivery.publish(_MISATTRIBUTED)
    assert spoken == [_MISATTRIBUTED]


async def test_protected_examples_and_hypothetical_speech_remain_streamable():
    spoken = []
    examples = (
        f'If I said "{_USER_WORDS}" that would be a strange example. ',
        f'An example of a transcript:\n\n```text\nI said "{_USER_WORDS}"\n```\n\nEnd of example. ',
    )
    with bind_turn_evidence_custody(session_id="home", turn_id="first"):
        assert record_turn_transcript([stamp_runtime_payload({"user": _USER_WORDS, "aura": _REPLY_WORDS})])
        for text in examples:
            delivery = ReplyPreviewDelivery.for_current_turn(SimpleNamespace(publish_threadsafe=spoken.append), {
                "user_surface_validation_prompt": "Can you illustrate this with a hypothetical quote?",
            })
            await delivery.publish(text)
    assert spoken == list(examples)


async def test_explicitly_requested_fiction_can_contain_the_same_words_as_the_transcript():
    spoken = []
    with bind_turn_evidence_custody(session_id="home", turn_id="first"):
        assert record_turn_transcript([stamp_runtime_payload({"user": _USER_WORDS, "aura": _REPLY_WORDS})])
        delivery = ReplyPreviewDelivery.for_current_turn(SimpleNamespace(publish_threadsafe=spoken.append), {
            "user_surface_validation_prompt": "Write a monologue for a theater teacher.",
        })
        await delivery.publish(_MISATTRIBUTED)
    assert spoken == [_MISATTRIBUTED]


async def test_a_quote_cut_at_an_internal_sentence_waits_until_its_attribution_can_be_read():
    spoken = []
    with bind_turn_evidence_custody(session_id="home", turn_id="first"):
        assert record_turn_transcript([stamp_runtime_payload({"user": _USER_WORDS, "aura": _REPLY_WORDS})])
        delivery = ReplyPreviewDelivery.for_current_turn(SimpleNamespace(publish_threadsafe=spoken.append), {
            "user_surface_validation_prompt": "What did we say?",
        })
        await delivery.publish(f'I said "{_USER_WORDS} ')
        await delivery.publish(f'I said "{_USER_WORDS}" ')
    assert spoken == []


def test_preview_keeps_the_same_complete_admitted_pairs_as_terminal_delivery():
    previous = "Earlier user. " * 3_000
    with bind_turn_evidence_custody(session_id="home", turn_id="first"):
        assert record_turn_transcript([
            stamp_runtime_payload({"user": previous, "aura": "Earlier assistant."}),
            stamp_runtime_payload({"user": _USER_WORDS, "aura": _REPLY_WORDS}),
        ])
        delivery = ReplyPreviewDelivery.for_current_turn(SimpleNamespace(), {
            "user_surface_validation_prompt": "What do you remember?",
        })
    assert delivery.dialogue == (
        {"role": "user", "content": previous.strip()}, {"role": "assistant", "content": "Earlier assistant."},
        {"role": "user", "content": _USER_WORDS}, {"role": "assistant", "content": _REPLY_WORDS},
    )


async def test_unavailable_speaker_reader_leaves_existing_preview_checks_in_charge(monkeypatch):
    from core.conversation import quoted_speech_attribution

    spoken = []
    with bind_turn_evidence_custody(session_id="home", turn_id="first"):
        assert record_turn_transcript([stamp_runtime_payload({"user": _USER_WORDS, "aura": _REPLY_WORDS})])
        delivery = ReplyPreviewDelivery.for_current_turn(SimpleNamespace(publish_threadsafe=spoken.append), {
            "user_surface_validation_prompt": "What did we say?",
        })

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("Reader unavailable")

    monkeypatch.setattr(quoted_speech_attribution, "quoted_speech_attribution_conflicts", unavailable)
    ordinary = 'That was an "important evening" in many respects. '
    await delivery.publish(ordinary)
    assert spoken == [ordinary]


async def test_mlx_captures_speaker_evidence_when_registering_the_preview(monkeypatch):
    from core.brain.llm.mlx_client import MLXLocalClient
    from core.conversation.reply_stream import ReplyStreamChannel, bind_reply_stream

    client = object.__new__(MLXLocalClient)
    client._pending_generations = {}
    client._active_generations = 0
    client.max_tokens = 512
    client._current_request_id = None
    client._foreground_generation_watchdog = None
    monkeypatch.setattr(client, "_deadline_bound_first_token_hard_ceiling", lambda *a, **k: 10.)
    monkeypatch.setattr(client, "_start_foreground_first_token_watchdog", lambda *a, **k: None)
    monkeypatch.setattr(client, "_mark_generation_started", lambda *a, **k: None)
    channel = ReplyStreamChannel()
    future = Future()
    with bind_turn_evidence_custody(session_id="home", turn_id="first"):
        assert record_turn_transcript([stamp_runtime_payload({"user": _USER_WORDS, "aura": _REPLY_WORDS})])
        with bind_reply_stream(channel):
            client._generate_inner_part_3(SimpleNamespace(remaining=10.), True, future, "What do you remember?",
                                          {"stream_user_surface": True,
                                           "user_surface_validation_prompt": "What do you remember?"}, "current")
            frame = {"id": "current", "action": "generate", "status": "progress", "reply_preview": _MISATTRIBUTED}
            await publish_owned_reply_preview(client._pending_generations, client._pending_reply_previews, frame)
            assert channel.stats.published == 0
    channel.close()
