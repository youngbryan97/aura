# skills/listen.py
# AURA v5.3: Sovereign Listener (Local-Only)

import asyncio
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from core.perception.acoustic_measurement import AcousticMeasurement, measure_acoustic_signal
from core.runtime.errors import record_degradation
from core.skills.what_every_skill_gives_back import THE_SHARED_RESULT

try:
    import sounddevice as sd
    _SOUNDDEVICE_IMPORT_ERROR: Exception | None = None
except (ImportError, AttributeError, RuntimeError) as exc:  # pragma: no cover - depends on host audio bindings
    sd = None
    _SOUNDDEVICE_IMPORT_ERROR = exc

from core.skills.base_skill import BaseSkill
from core.voice.microphone_authority import record_sounddevice_array

logger = logging.getLogger("Skills.Audio")

# ----------------------------------------------------
# Global Audio State
# ----------------------------------------------------
_AUDIO_LOCK = threading.Lock()
_AUDIO_INITIALIZED = False
MIC_TIMEOUT_SECONDS = 10

# ----------------------------------------------------
# Audio Initialization (Safe for macOS)
# ----------------------------------------------------

def _initialize_audio():
    global _AUDIO_INITIALIZED
    if _AUDIO_INITIALIZED:
        return
    if sd is None:
        error = RuntimeError(f"sounddevice unavailable: {_SOUNDDEVICE_IMPORT_ERROR}")
        record_degradation('listen', error)
        logger.error("Audio initialization failed: %s", error)
        raise error
    try:
        # Pre-warm PortAudio
        sd.query_devices()
        logger.info("PortAudio subsystem pre-warmed.")
        _AUDIO_INITIALIZED = True
    except (RuntimeError, AttributeError, TypeError, ValueError) as e:
        record_degradation('listen', e)
        logger.error("Audio initialization failed: %s", e)
        raise

def _get_default_input_device():
    if sd is None:
        error = RuntimeError(f"sounddevice unavailable: {_SOUNDDEVICE_IMPORT_ERROR}")
        record_degradation('listen', error)
        logger.error("Error querying audio devices: %s", error)
        raise RuntimeError(f"No audio input device available. Ensure a microphone is connected. Details: {error}") from error
    try:
        devices = sd.query_devices()
        for i, device in enumerate(devices):
            if device['max_input_channels'] > 0:
                if "Microphone" in device['name'] or "Built-in" in device['name']:
                    return i
        return sd.default.device[0]
    except (RuntimeError, AttributeError, TypeError, ValueError) as e:
        record_degradation('listen', e)
        logger.error("Error querying audio devices: %s", e)
        raise RuntimeError(f"No audio input device available. Ensure a microphone is connected. Details: {e}") from e

# ----------------------------------------------------
# Recording (Thread Safe)
# ----------------------------------------------------

@dataclass(frozen=True, slots=True)
class _AudioCapture:
    samples: np.ndarray | None
    measurement: AcousticMeasurement | None
    capture_end_ns: int


def _record_sync(duration: float, fs: int = 16000, *, for_transcription: bool = True) -> _AudioCapture:
    """Synchronous recording — Faster-Whisper prefers 16kHz."""
    with _AUDIO_LOCK:
        _initialize_audio()
        
        device = _get_default_input_device()
        if device is None:
            logger.error("No input device found!")
            raise RuntimeError("No input device available")

        device_info = sd.query_devices(device)
        logger.info("Selected Device: %s (Index: %s)", device_info['name'], device)
        
        logger.info("Recording from device %s at %sHz for %ss...", device, fs, duration)
        
        recording = record_sounddevice_array(
            sd,
            holder="skills.listen",
            source="listen_skill",
            mode="focused",
            frames=int(duration * fs),
            samplerate=fs,
            channels=1,
            dtype="int16",
            device=device,
            preemptible=False,
        )
        
        capture_end_ns = time.monotonic_ns()
        samples = recording.reshape(-1).astype(np.float32) / 32768.0
        measurement = measure_acoustic_signal(samples, fs)
        return _AudioCapture(samples if for_transcription else None, measurement, capture_end_ns)


# ----------------------------------------------------
# AudioListenerSkill Implementation
# ----------------------------------------------------

class ListenInput(BaseModel):
    duration: float = Field(5.0, gt=0, allow_inf_nan=False, description="Seconds to listen for audio input.")
    measure_only: bool = Field(False, description="Measure the captured signal without transcribing or saving a file.")

class AudioListenerSkill(BaseSkill):
    #: What a caller gets back. The shared part only: every skill
    #: here returns `ok`, and a schema claiming to be complete
    #: would be wrong for every one that adds a field.
    result_schema = THE_SHARED_RESULT

    name = "listen"
    description = "Listen to microphone input, measure the acoustic signal, and optionally transcribe speech using local Whisper."
    effect_scope = "read_write_artifacts"
    input_model = ListenInput

    def _get_engine(self):
        """Use the canonical governed speech-to-text worker."""
        from core.senses.voice_socket_logic import get_whisper_model

        return get_whisper_model("tiny")

    async def execute(self, params: ListenInput, context: dict[str, Any]) -> dict[str, Any]:
        """Execute audio capture and transcription."""
        if isinstance(params, dict):
            try:
                params = ListenInput(**params)
            except (RuntimeError, AttributeError, TypeError, ValueError) as e:
                record_degradation('listen', e)
                return {"ok": False, "error": f"Invalid input: {e}"}

        duration = float(params.duration)
        fs = 16000 # Standard for Whisper
        
        try:
            # Record
            capture = await asyncio.wait_for(
                asyncio.to_thread(_record_sync, duration, fs, for_transcription=not params.measure_only),
                timeout=duration + MIC_TIMEOUT_SECONDS
            )
            
            observation = {"capture_end_ns": capture.capture_end_ns,
                           "acoustic_measurements": capture.measurement.intervals() if capture.measurement else {}}
            if params.measure_only:
                if capture.measurement is None:
                    return {"ok": False, "error": "The bounded acoustic measurement was unavailable.", **observation}
                return {"ok": True, "summary": "Captured and measured the acoustic signal.", **observation}
            if capture.samples is None:
                return {"ok": False, "error": "The captured audio was unavailable for transcription.", **observation}

            def transcribe() -> dict[str, Any]:
                engine = self._get_engine()
                if not engine:
                    return {"ok": False, "error": "The canonical transcription worker is unavailable.",
                            "transcription_status": "unavailable", **observation}
                try:
                    segments, _ = engine.transcribe(capture.samples, beam_size=5)
                    text = " ".join(str(segment.text).strip() for segment in segments).strip()
                except (RuntimeError, AttributeError, TypeError, ValueError, OSError) as exc:
                    record_degradation("listen", exc, severity="warning",
                                       action="retained acoustic measurements after transcription failed")
                    return {"ok": False, "error": "Transcription failed.",
                            "transcription_status": "failed", **observation}
                return {"ok": True, "transcription": text,
                        "transcription_status": "transcribed" if text else "no_speech",
                        "summary": f"Heard: {text}" if text else "No speech was detected in the captured signal.",
                        **observation}

            return await asyncio.to_thread(transcribe)
        # not a failure: the wait ran out, which is what the timeout was set to decide.
        except TimeoutError:
            return {
                "ok": False,
                "error": "Microphone access timed out."
            }
        except (RuntimeError, AttributeError) as e:
            record_degradation('listen', e)
            logger.error("Audio capture failed: %s", e)
            return {"ok": False, "error": f"Audio capture failed: {e}"}
