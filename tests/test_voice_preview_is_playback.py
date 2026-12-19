"""A selected voice plays a sample without inventing a conversation turn."""
from unittest.mock import AsyncMock

import pytest

from core.voice.duplex.mind_bridge import MindBridge
from core.voice.duplex.protocol import AudioOpcode
from core.voice.duplex.prosody import ProsodySpec
from core.voice.duplex.session import DuplexVoiceSession


@pytest.mark.asyncio
async def test_voice_preview_never_enters_cognition_or_the_transcript(monkeypatch):
    responder = AsyncMock(side_effect=AssertionError("preview entered cognition"))
    events = []

    async def send_json(payload):
        events.append(payload)

    session = DuplexVoiceSession(
        session_id="preview-test", send_json=send_json, send_binary=AsyncMock(),
        mind=MindBridge(session_id="preview-test", responder=responder),
    )
    monkeypatch.setattr(session._tts, "available_voices", lambda: ["alba"])
    play = AsyncMock()
    monkeypatch.setattr(session, "_speak_aside", play)
    try:
        await session.handle_command({"command": "set_voice", "voice": "alba", "preview": True})
        await session._turn_task
        play.assert_awaited_once_with(
            "Okay. Here's how I sound now.", AudioOpcode.BACKCHANNEL, 1.0, nominal=True,
        )
        responder.assert_not_awaited()
        assert not any(event["type"] in {"voice.final", "voice.reply"} for event in events)
    finally:
        session._tts.shutdown()


@pytest.mark.asyncio
async def test_voice_audition_does_not_inherit_the_previous_conversations_delivery(monkeypatch):
    session = DuplexVoiceSession(
        session_id="nominal-preview", send_json=AsyncMock(), send_binary=AsyncMock(),
        mind=MindBridge(session_id="nominal-preview", responder=AsyncMock()),
    )
    session._voice_override = 'aura_kiwi'
    session._config.tts.speed = 1.0
    monkeypatch.setattr(session, '_prosody_spec', lambda: ProsodySpec(
        voice='another_voice', speed=1.15, gain=.8, onset_bend_cents=100, glide_ms=200,
    ))
    synthesize = AsyncMock(return_value=None)
    monkeypatch.setattr(session._tts, 'synthesize', synthesize)
    try:
        await session._speak_aside('A voice sample.', AudioOpcode.BACKCHANNEL, 1.0, nominal=True)
        spec = synthesize.await_args.args[1]
        assert (spec.voice, spec.speed, spec.gain) == ('aura_kiwi', 1.0, 1.0)
        assert spec.onset_bend_cents == 0 and spec.glide_ms == 0
    finally:
        session._tts.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [None, "resumed", "endpoint", "closed_floor", "past_pause"])
async def test_backchannel_is_only_sent_and_reported_while_its_pause_still_exists(monkeypatch, change):
    import asyncio
    from types import SimpleNamespace

    import numpy as np

    from core.voice.duplex.backchannel import BackchannelDecision
    from core.voice.duplex.protocol import EVT_BACKCHANNEL
    from core.voice.duplex.session import SessionState
    from core.voice.duplex.vad_gate import SpeechEvent

    now = [10.0]
    monkeypatch.setattr("core.voice.duplex.session.monotonic_time", lambda: now[0])
    started, finish = asyncio.Event(), asyncio.Event()
    events = []

    async def synthesize(text, *_args):
        started.set()
        await finish.wait()
        return SimpleNamespace(text=text, samples=np.zeros(32, dtype=np.float32))

    async def send_audio(_payload):
        events.append("audio")

    async def send_event(payload):
        events.append(payload["type"])

    mind = SimpleNamespace(publish=AsyncMock(), stop_activity_watch=AsyncMock())
    session = DuplexVoiceSession(
        session_id="bounded-backchannel", send_json=send_event, send_binary=send_audio,
        asr=SimpleNamespace(), tts=SimpleNamespace(synthesize=synthesize), mind=mind,
    )
    session._state = SessionState.USER_SPEAKING
    session._floor_explicitly_open = True
    session._capture_available = True
    monkeypatch.setattr(session, "_prosody_spec", lambda: ProsodySpec(voice="alba", speed=1.0))
    monkeypatch.setattr(session, "_maybe_schedule_partial", lambda: None)
    monkeypatch.setattr(session, "_maybe_speculate_final", lambda *_args: None)
    monkeypatch.setattr(session._endpointer, "evaluate", lambda **_kwargs: SimpleNamespace(should_end=False))
    monkeypatch.setattr(session._backchannel, "consider", lambda **_kwargs: BackchannelDecision(True, "mhm.", "neutral", 0.4))
    await session._on_pause(250.0, 4000.0)
    (aside,) = session._side_tasks
    await asyncio.wait_for(started.wait(), 2)
    assert not events
    if change == "resumed":
        session._vad = SimpleNamespace(in_speech=True, process=lambda _frame: SimpleNamespace(event=SpeechEvent.RESUMED))
        await session._process_frame(np.zeros(512, dtype=np.float32))
    elif change == "endpoint":
        session._state = SessionState.THINKING
    elif change == "closed_floor":
        session._ambient_gate = object()
        await session.handle_command({"command": "set_floor", "open": False})
        await session.handle_command({"command": "set_floor", "open": True})
    elif change == "past_pause":
        now[0] += 1.0
    finish.set()
    await asyncio.wait_for(aside, 2)
    if change is None:
        assert events == ["audio", EVT_BACKCHANNEL]
        mind.publish.assert_awaited_once_with("backchannel", {"text": "mhm.", "register": "neutral"})
    else:
        assert events == []
        mind.publish.assert_not_awaited()
    await session.close()
