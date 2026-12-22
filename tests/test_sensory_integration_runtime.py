from __future__ import annotations

import asyncio
import base64

import pytest

from core.container import ServiceContainer
from core.perception.multimodal_sync import Modality, MultimodalSynchronizer
from core.perception.sensory_integration import (
    HearingSystem,
    SensoryModality,
    SensorySystem,
    VisionSystem,
)


@pytest.mark.asyncio
async def test_in_memory_camera_data_reaches_primary_vision_lane() -> None:
    captured: dict[str, object] = {}

    class Brain:
        async def think(self, prompt, **kwargs):
            captured["prompt"] = prompt
            captured["images"] = kwargs.get("images")
            return "A person is standing beside a whiteboard."

    ServiceContainer.clear()
    ServiceContainer.register_instance("cognitive_engine", Brain(), required=False)
    encoded = base64.b64encode(b"jpeg-bytes").decode("ascii")

    try:
        result = await VisionSystem().analyze({"type": "image", "data": encoded})

        assert result["scene_description"] == "A person is standing beside a whiteboard."
        assert captured["images"] == [encoded]
    finally:
        ServiceContainer.clear()


@pytest.mark.asyncio
async def test_sensory_memory_drops_raw_base64_and_publishes_redacted_fusion() -> None:
    raw_image = base64.b64encode(b"private-camera-frame" * 100).decode("ascii")

    class Vision:
        async def capture(self, **_kwargs):
            return {"type": "image", "data": raw_image, "timestamp": 1_700_000_000.0}

        async def analyze(self, _capture):
            return {
                "scene_description": "Bryan at a private whiteboard",
                "faces_detected": 1,
                "objects_detected": ["whiteboard"],
            }

    ServiceContainer.clear()
    synchronizer = MultimodalSynchronizer()
    ServiceContainer.register_instance(
        "multimodal_synchronizer",
        synchronizer,
        required=False,
    )
    system = SensorySystem()
    system.vision = Vision()

    try:
        result = await system.perceive(SensoryModality.VISION)
        stored = system.get_recent_perceptions(count=1)[0]
        frame = synchronizer.fuse("sensory-system-vision")

        assert result["data"]["data"] == raw_image
        assert "data" not in stored["data"]
        assert stored["data"]["raw_retained"] is False
        assert stored["data"]["encoded_chars"] == len(raw_image)
        assert stored["privacy"]["raw_media_retained"] is False
        assert frame.has_usable(Modality.VISION) is True
        assert frame.belief("scene.face_count").value == 1
        assert raw_image not in repr(system.sensory_memory)
        assert "Bryan at a private whiteboard" not in repr(synchronizer.get_status())
    finally:
        ServiceContainer.clear()


@pytest.mark.asyncio
async def test_same_modality_captures_are_serialized_and_memory_is_copy_out() -> None:
    class Vision:
        def __init__(self):
            self.active = 0
            self.max_active = 0

        async def capture(self, **_kwargs):
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            await asyncio.sleep(0.01)
            return {"type": "image", "data": "cHJpdmF0ZQ=="}

        async def analyze(self, _capture):
            await asyncio.sleep(0.01)
            self.active -= 1
            return {"scene_description": "bounded", "faces_detected": 0}

    system = SensorySystem()
    vision = Vision()
    system.vision = vision

    await asyncio.gather(
        system.perceive(SensoryModality.VISION),
        system.perceive(SensoryModality.VISION),
    )

    assert vision.max_active == 1
    exported = system.get_recent_perceptions(count=2)
    exported[0]["modality"] = "mutated"
    assert system.get_recent_perceptions(count=2)[0]["modality"] == "vision"


@pytest.mark.asyncio
async def test_audio_and_text_publish_without_raw_content_in_fusion() -> None:
    class Hearing:
        async def listen(self, **_kwargs):
            return {"type": "audio", "path": "/private/recording.wav", "duration": 1.5}

        async def transcribe(self, _audio):
            return {"text": "private spoken instruction", "confidence": 0.91}

    ServiceContainer.clear()
    synchronizer = MultimodalSynchronizer()
    ServiceContainer.register_instance(
        "multimodal_synchronizer",
        synchronizer,
        required=False,
    )
    system = SensorySystem()
    system.hearing = Hearing()

    try:
        await system.perceive(SensoryModality.HEARING)
        await system.perceive(SensoryModality.TEXT, text="private typed instruction")
        frame = synchronizer.fuse("sensory-system-audio-text")

        assert frame.has_usable(Modality.AUDIO) is True
        assert frame.has_usable(Modality.SPEECH) is True
        assert frame.has_usable(Modality.TEXT) is True
        assert frame.belief("speech.transcript_available").value is True
        status_text = repr(synchronizer.get_status())
        assert "private spoken instruction" not in status_text
        assert "private typed instruction" not in status_text
    finally:
        ServiceContainer.clear()


@pytest.mark.asyncio
async def test_hearing_transcription_uses_canonical_local_stt(monkeypatch) -> None:
    class Segment:
        def __init__(self, text: str) -> None:
            self.text = text

    class Info:
        language = "en"
        language_probability = 0.93

    class Model:
        def transcribe(self, path, *, beam_size):
            assert path == "/tmp/aura-audio.wav"
            assert beam_size == 5
            return [Segment(" Aura hears"), Segment(" locally. ")], Info()

    monkeypatch.setattr(
        "core.senses.voice_socket_logic.get_whisper_model",
        lambda _name: Model(),
    )

    result = await HearingSystem().transcribe({"path": "/tmp/aura-audio.wav"})

    assert result["text"] == "Aura hears locally."
    assert result["language"] == "en"
    assert result["confidence"] is None
    assert result["language_confidence"] == 0.93
    assert result["backend"] == "canonical_whisper"
    assert result["disposition"] == "transcribed"
    assert "error" not in result


@pytest.mark.asyncio
async def test_hearing_transcription_fails_truthfully_without_local_stt(monkeypatch) -> None:
    monkeypatch.setattr(
        "core.senses.voice_socket_logic.get_whisper_model",
        lambda _name: None,
    )

    result = await HearingSystem().transcribe({"path": "/tmp/aura-audio.wav"})

    assert result["text"] == ""
    assert result["error"] == "canonical_stt_unavailable"
    assert result["disposition"] == "unavailable"
    assert result["backend"] == "canonical_whisper"


@pytest.mark.asyncio
async def test_audio_grounding_and_transcription_share_an_in_memory_capture(monkeypatch):
    import sys
    from types import SimpleNamespace

    import numpy as np

    from core.perception import sensory_integration

    rate = 44100
    signal = (0.2 * np.sin(2 * np.pi * 320 * np.arange(rate) / rate)).astype(np.float32)
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace())
    monkeypatch.setattr(sensory_integration, "record_sounddevice_array",
                        lambda *a, **k: signal.reshape(-1, 1))
    async def available(self):
        return True
    monkeypatch.setattr(HearingSystem, "_get_microphone_available", available)
    class Model:
        def transcribe(self, source, *, beam_size):
            assert isinstance(source, np.ndarray) and source.shape == (16000,)
            return [SimpleNamespace(text="observed audio")], SimpleNamespace(language="en")
    monkeypatch.setattr("core.senses.voice_socket_logic.get_whisper_model", lambda _name: Model())
    ServiceContainer.clear()
    synchronizer = MultimodalSynchronizer()
    ServiceContainer.register_instance("multimodal_synchronizer", synchronizer, required=False)
    try:
        system = SensorySystem()
        observed = await system.perceive(SensoryModality.HEARING, duration=1.0)
        data = observed["data"]
        assert observed["interpretation"]["text"] == "observed audio"
        assert "_audio_samples" not in data and "path" not in data and data["raw_retained"] is False
        assert "_audio_samples" not in system.hearing.last_recording
        assert system.get_recent_perceptions()[0]["privacy"]["raw_media_retained"] is False
        frame = synchronizer.fuse("measured-acoustic-capture")
        assert frame.has_usable(Modality.AUDIO)
        assert frame.observations[Modality.AUDIO].observed_monotonic_ns == data["capture_end_ns"]
        assert frame.belief("audio.dominant_spectral_band_hz.lower").value <= 320
        assert frame.belief("audio.dominant_spectral_band_hz.upper").value >= 320
    finally:
        ServiceContainer.clear()


@pytest.mark.asyncio
async def test_listen_skill_can_measure_without_transcription_or_a_file(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from core.skills import listen

    rate = 16000
    signal = (6000 * np.sin(2 * np.pi * 500 * np.arange(rate) / rate)).astype(np.int16)
    device = SimpleNamespace(name="fixture", max_input_channels=1)
    mock = SimpleNamespace(query_devices=lambda *a: {"name": device.name}, default=SimpleNamespace())
    monkeypatch.setattr(listen, "sd", mock)
    monkeypatch.setattr(listen, "_initialize_audio", lambda: None)
    monkeypatch.setattr(listen, "_get_default_input_device", lambda: 0)
    monkeypatch.setattr(listen, "record_sounddevice_array", lambda *a, **k: signal.reshape(-1, 1))
    monkeypatch.setattr(listen.AudioListenerSkill, "_get_engine", lambda self: pytest.fail("no transcription needed"))
    result = await listen.AudioListenerSkill().execute({"duration": 1.0, "measure_only": True}, {})
    assert result["ok"] is True
    low, high = result["acoustic_measurements"]["dominant_spectral_band_hz"]
    assert low <= 500 <= high
    assert "transcription" not in result

    class Model:
        def transcribe(self, samples, *, beam_size):
            assert isinstance(samples, np.ndarray) and samples.shape == (rate,)
            return [SimpleNamespace(text="heard through the canonical worker")], None
    monkeypatch.setattr(listen.AudioListenerSkill, "_get_engine", lambda self: Model())
    speech = await listen.AudioListenerSkill().execute({"duration": 1.0}, {})
    assert speech["transcription"] == "heard through the canonical worker"
    assert speech["transcription_status"] == "transcribed"


@pytest.mark.asyncio
async def test_explicit_audio_destination_retains_a_decodable_recording(monkeypatch, tmp_path):
    import io
    import sys
    import wave
    from types import SimpleNamespace

    import numpy as np

    from core.perception import sensory_integration

    destination = str(tmp_path / "recording.wav")
    rate = 44100
    samples = np.zeros((rate, 1), dtype=np.float32)
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace())
    monkeypatch.setattr(sensory_integration, "record_sounddevice_array", lambda *a, **k: samples)

    async def available(self):
        return True

    def write_bytes(path, payload, *, source):
        assert path == destination
        assert source == "sensory_integration.hearing"
        with wave.open(io.BytesIO(payload)) as recording:
            assert recording.getframerate() == rate
            assert recording.getnframes() == rate
            assert recording.getnchannels() == 1

    class Model:
        def transcribe(self, source, *, beam_size):
            assert source == destination
            return [SimpleNamespace(text="saved recording")], None

    monkeypatch.setattr(HearingSystem, "_get_microphone_available", available)
    monkeypatch.setattr("core.runtime.file_write_gateway.get_file_write_gateway",
                        lambda: SimpleNamespace(write_bytes=write_bytes))
    monkeypatch.setattr("core.senses.voice_socket_logic.get_whisper_model", lambda _name: Model())
    ServiceContainer.clear()
    synchronizer = MultimodalSynchronizer()
    ServiceContainer.register_instance("multimodal_synchronizer", synchronizer, required=False)
    try:
        system = SensorySystem()
        result = await system.perceive(SensoryModality.HEARING, duration=1.0, save_path=destination)
        assert result["data"]["path"] == destination
        assert result["data"]["raw_retained"] is True
        assert "_audio_samples" not in result["data"]
        assert result["interpretation"]["text"] == "saved recording"
        assert system.get_recent_perceptions()[0]["privacy"]["raw_media_retained"] is True
        frame = synchronizer.fuse("saved-audio")
        assert "raw_audio_saved" in frame.observations[Modality.AUDIO].quality_flags
    finally:
        ServiceContainer.clear()
