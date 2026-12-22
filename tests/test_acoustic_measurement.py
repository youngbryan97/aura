"""Ground measured audio without requiring a voice classifier or transcription."""

import sys
import time
from types import SimpleNamespace

import numpy as np

from core.container import ServiceContainer
from core.perception.acoustic_measurement import measure_acoustic_signal
from core.perception.multimodal_sync import Modality, MultimodalSynchronizer
from core.perception.sensory_runtime import MicProvider, SensoryRuntime

RATE = 16_000


def _tone(frequency, seconds=1.0):
    times = np.arange(int(RATE * seconds)) / RATE
    return (0.25 * np.sin(2 * np.pi * frequency * times)).astype(np.float32)


def test_a_repeated_acoustic_band_and_levels_are_measured_from_samples():
    reading = measure_acoustic_signal(_tone(440), RATE)
    assert reading and reading.sample_count == RATE and reading.spectral_windows == 4
    assert reading.spectral_band_hz[0] <= 440 <= reading.spectral_band_hz[1]
    assert reading.spectral_band_hz[1] - reading.spectral_band_hz[0] <= 8
    assert reading.rms[0] <= 250_000 / np.sqrt(2) <= reading.rms[1]
    assert reading.peak == (250_000, 250_000)
    assert reading.capture_sha256 != measure_acoustic_signal(_tone(660), RATE).capture_sha256


def test_silence_noise_and_competing_components_do_not_get_a_narrow_band():
    random = np.random.default_rng(571)
    for signal in (
        np.zeros(RATE, dtype=np.float32),
        random.uniform(-0.25, 0.25, RATE),
        _tone(440) + _tone(880),
        np.concatenate((_tone(440, 0.5), _tone(880, 0.5))),
    ):
        reading = measure_acoustic_signal(signal, RATE)
        assert reading is not None and reading.spectral_band_hz is None
        assert "dominant_spectral_band_hz" not in reading.intervals()
    assert measure_acoustic_signal(np.array([np.nan], dtype=np.float32), RATE) is None


def test_the_normal_capture_publishes_measured_audio_even_without_speech(monkeypatch):
    from core.perception import sensory_runtime

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace())
    monkeypatch.setattr(sensory_runtime, "record_sounddevice_array", lambda *args, **kwargs: _tone(660).reshape(-1, 1))
    mic = MicProvider(sample_rate=RATE)
    transcript_start = []
    def transcribe(_):
        transcript_start.append(time.monotonic_ns())
        return ""
    monkeypatch.setattr(mic, "_transcribe", transcribe)
    synchronizer = MultimodalSynchronizer()
    ServiceContainer.clear()
    ServiceContainer.register_instance("multimodal_synchronizer", synchronizer, required=False)
    try:
        runtime = SensoryRuntime(mic=mic)
        sound = runtime.listen(seconds=2.0)
        assert sound.captured and sound.duration_s == 1.0
        assert sound.capture_end_ns <= transcript_start[0]
        frame = synchronizer.fuse("acoustic-read")
        assert frame.has_usable(Modality.AUDIO)
        event = frame.observations[Modality.AUDIO]
        assert event.observed_monotonic_ns == sound.capture_end_ns
        assert event.privacy.raw_retained is False
        assert frame.belief("audio.dominant_spectral_band_available").value is True
        assert frame.belief("audio.dominant_spectral_band_hz.lower").value <= 660
        assert frame.belief("audio.dominant_spectral_band_hz.upper").value >= 660
        assert not frame.has_usable(Modality.SPEECH)
    finally:
        ServiceContainer.clear()


def test_scalar_measurements_reject_untyped_or_excessive_values():
    from core.perception.acoustic_measurement import acoustic_claim_values
    intervals = measure_acoustic_signal(_tone(440), RATE).intervals()
    assert acoustic_claim_values(intervals)["audio.dominant_spectral_band_available"]
    assert not acoustic_claim_values({**intervals, "unrelated": [0, 1]})
    assert not acoustic_claim_values({**intervals, "sample_count": [True, 3]})
    assert not acoustic_claim_values({**intervals, "peak_micro_full_scale": [500, 400]})


def test_on_demand_transcription_uses_the_canonical_worker(monkeypatch):
    class Model:
        def transcribe(self, source, *, beam_size):
            assert source.shape == (RATE,) and beam_size == 5
            return [SimpleNamespace(text="shared speech worker")], None
    monkeypatch.setattr("core.senses.voice_socket_logic.get_whisper_model", lambda _name: Model())
    assert MicProvider(sample_rate=8000)._transcribe(np.zeros(8000, dtype=np.float32)) == "shared speech worker"
