"""Keep the particular word, its acoustic evidence and its place in the turn."""

from __future__ import annotations

import asyncio
from itertools import combinations, product
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from core.voice.duplex.addressivity import AddressVerdict
from core.voice.duplex.echo_guard import EchoGuard
from core.voice.duplex.mind_bridge import MindBridge
from core.voice.duplex.paralinguistics import DeliveryReading, SpeakerBaseline
from core.voice.duplex.session import DuplexVoiceSession, TurnMetrics
from core.voice.duplex.streaming_asr import Transcript
from core.voice.duplex.style import StyleController
from core.voice.duplex.timed_emphasis import TimedWord, locate_emphasis

_RATE = 16_000


def _speech(words: str, stressed: int) -> tuple[np.ndarray, tuple[TimedWord, ...]]:
    samples = []
    timings = []
    cursor = 0
    for i, word in enumerate(words.split()):
        duration, pitch, amplitude = (0.6, 230, 0.6) if stressed == i else (0.20, 150, 0.2)
        t = np.arange(int(_RATE * duration)) / _RATE
        tone = (amplitude * np.sin(2 * np.pi * pitch * t)).astype(np.float32)
        timings.append((word, cursor / _RATE, (cursor + len(tone)) / _RATE))
        gap = np.zeros(int(_RATE * 0.08), dtype=np.float32)
        samples.extend([tone, gap])
        cursor += len(tone) + len(gap)
    return np.concatenate(samples), tuple(timings)


def _read(transcript: str, audio: np.ndarray, words: tuple[TimedWord, ...]) -> DeliveryReading:
    session = DuplexVoiceSession.__new__(DuplexVoiceSession)
    session._speaker_baseline = SpeakerBaseline()
    session._read_delivery(audio, transcript, words)
    return session._delivery


def test_every_reported_occurrence_is_forced_by_the_word_order() -> None:
    # Compare the two scans to exhaustive enumeration, including partial timings.
    for n in range(1, 6):
        for tokens in product(("a", "b"), repeat=n):
            for count in range(1, n + 1):
                alternatives: dict[tuple[str, ...], list[tuple[int, ...]]] = {}
                for indices in combinations(range(n), count):
                    key = tuple(tokens[i] for i in indices)
                    alternatives.setdefault(key, []).append(indices)
                for timed, choices in alternatives.items():
                    spans = [(word, float(i), i + 0.5) for i, word in enumerate(timed)]
                    located = locate_emphasis(" ".join(tokens), spans, tuple(range(count)))
                    assert [(int(m.start_s), m.word_number) for m in located] == [
                        (i, places[0] + 1) for i, places in enumerate(zip(*choices, strict=True))
                        if len(set(places)) == 1
                    ]


@pytest.mark.parametrize(("index", "quoted"), [(2, True), (5, False)])
def test_stress_moves_between_the_quoted_and_unquoted_word(index: int, quoted: bool) -> None:
    transcript = "They said “here”. I meant here."
    audio, timings = _speech("they said here i meant here", index)
    reading = _read(transcript, audio, timings)
    mark, = reading.emphasis
    assert reading.stressed == ("here",)
    assert mark.word_number == index + 1
    assert mark.in_quote_or_code is quoted
    assert transcript[mark.start:mark.end] == mark.text
    assert mark.start == (transcript.index("here") if quoted else transcript.rindex("here"))
    assert (mark.start_s, mark.end_s) == timings[index][1:]
    assert ("inside quoted text" in reading.as_context()) is quoted


def test_an_untimed_repeat_leaves_the_stress_unplaced() -> None:
    audio, timings = _speech("I said we we should go", 2)
    partial = timings[:3] + timings[4:]
    reading = _read("I said we we should go", audio, partial)
    assert reading.stressed == ()
    assert reading.emphasis == ()
    assert "emphasis" not in reading.as_context()


def test_missing_timings_elsewhere_and_a_changed_apostrophe_keep_a_forced_match() -> None:
    audio, timings = _speech("I I said i'm ready again", 3)
    partial = timings[1:]
    reading = _read("I, I said I’m ready again.", audio, partial)
    mark, = reading.emphasis
    assert (mark.text, mark.word_number, mark.in_quote_or_code) == ("I’m", 4, False)


@pytest.mark.parametrize("text", ["we agree to leave now", "we said to leave earlier", "we said leave to now"])
def test_inconsistent_timings_cannot_supply_words_to_the_bridge(text: str) -> None:
    audio, timings = _speech("we said to leave now", 2)
    assert _read(text, audio, timings).emphasis == ()


@pytest.mark.parametrize(("start", "end"), [
    (-0.5, 0.4), (0.1, 0.75), (0.7, 0.7), (0.6, 10.0), (0.7, float("inf")), (float("nan"), 0.8)
])
def test_out_of_order_or_invalid_audio_intervals_give_no_word_reading(start: float, end: float) -> None:
    audio, timings = _speech("we said to leave now", 2)
    damaged = timings[:2] + (("to", start, end),) + timings[3:]
    assert _read("we said to leave now", audio, damaged).emphasis == ()


@pytest.mark.parametrize(("direction", "description"), [(1, "rose"), (-1, "fell")])
def test_final_contour_is_an_observation_even_without_word_timings(direction: int, description: str) -> None:
    t = np.arange(_RATE) / _RATE
    hz = 190 + direction * np.maximum(0, t - 0.8) * 250
    signal = (0.25 * np.sin(np.cumsum(hz * 2 * np.pi / _RATE))).astype(np.float32)
    reading = _read("It's yours.", signal, ())
    assert reading.notable and not reading.emphasis
    assert reading.as_context() == f"[pitch {description} at the end of the utterance]"


def test_the_bridge_keeps_emphasis_separate_from_the_request() -> None:
    async def exercise() -> None:
        turns = []

        async def responder(transcript: str, *, effective_message: str, **kwargs) -> str:
            turns.append((transcript, effective_message.removesuffix(transcript)))
            return "Received."

        bridge = MindBridge(session_id="offline", responder=responder)
        bridge.publish = AsyncMock()
        bridge.notify_user_spoke = Mock()
        transcript = "They said “here”. I meant here."
        session = DuplexVoiceSession.__new__(DuplexVoiceSession)
        session._mind = bridge
        session._speaker_baseline = SpeakerBaseline()
        session._echo = EchoGuard()
        session._style = StyleController()
        session._metrics = TurnMetrics()
        session._send_json = AsyncMock()
        session._set_state = AsyncMock()
        session._hold_foreground = Mock()
        session._start_fillers = Mock()
        session._stop_fillers = Mock()
        session._speak_streamed_reply = AsyncMock(return_value=True)
        for admitted, index in ((False, 2), (True, 2), (True, 5)):
            audio, timings = _speech("they said here i meant here", index)
            session._speculative = Transcript(stable=transcript, is_final=True, words=timings)
            session._evaluate_addressivity = AsyncMock(return_value=AddressVerdict(admitted, "offline"))
            await session._run_turn(audio, "pause")
            event, evidence = bridge.publish.await_args.args
            if not admitted:
                assert not turns
                assert event == "not_addressed" and evidence == {"rung": "offline"}
                bridge.notify_user_spoke.assert_not_called()
                continue
            assert event == "user_turn" and evidence["transcript"] == transcript
            observed, = evidence["emphasis"]
            assert observed["word_number"] == index + 1
            assert (observed["start_s"], observed["end_s"]) == timings[index][1:]
        assert await bridge.respond(transcript) == "Received."
        assert [t[0] for t in turns] == [transcript] * 3
        assert "word 3 “here” inside quoted text" in turns[0][1]
        assert "word 6 “here”" in turns[1][1] and "inside quoted text" not in turns[1][1]
        assert "emphasis" not in turns[2][1]

    asyncio.run(exercise())
