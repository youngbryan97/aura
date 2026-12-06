"""Process-scoped model residency for full-duplex voice.

A socket is a conversation transport, not a model lifetime. Keeping model
ownership on the socket made every reconnect tear down Whisper, Kokoro, their
compiled kernels, and their model-lane leases. This runtime owns those heavy
resources until explicit lane eviction or process shutdown while handing each
session an isolated incremental-transcription state machine.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from concurrent.futures import Future
from dataclasses import asdict
from typing import Any

from core.brain.llm.models_let_go_when_idle import holds_a_model, not_idle_yet
from core.runtime.lockdep import LockRank, checked_lock
from core.runtime.wall_clock import monotonic_time
from core.voice.duplex.address_process import release_idle_address_process
from core.voice.duplex.config import DuplexConfig
from core.voice.duplex.streaming_asr import StreamingAsr, _WhisperBackend
from core.voice.duplex.tts_stream import StreamingTts

logger = logging.getLogger("Aura.Voice.ModelRuntime")


def _config_identity(config: DuplexConfig) -> str:
    payload = {
        "asr": asdict(config.asr),
        "tts": asdict(config.tts),
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class VoiceModelRuntime:
    """Heavy ASR/TTS resources shared by all sockets in this process."""

    def __init__(
        self,
        config: DuplexConfig,
        *,
        model_lane_controller: Any = None,
    ) -> None:
        self._config = config
        self._identity = _config_identity(config)
        self._asr_backend = _WhisperBackend(
            config.asr,
            model_lane_controller=model_lane_controller,
        )
        self._tts = StreamingTts(
            config.tts,
            model_lane_controller=model_lane_controller,
        )
        self._closed = False
        self._sessions: set[str] = set()
        self._idle_since = monotonic_time()
        self._reclaiming: Future[None] | None = None
        self._lock = checked_lock("voice.model_runtime.state", rank=LockRank.LEAF)

        holds_a_model(self)

    async def reserve_session(self, session_id: str) -> None:
        """Keep the shared models available until the transport releases its claim."""
        while True:
            with self._lock:
                if self._closed:
                    raise RuntimeError("voice_model_runtime_closed")
                pending = self._reclaiming
                if pending is None:
                    self._sessions.add(session_id)
                    return
            await asyncio.shield(asyncio.wrap_future(pending))

    def release_session(self, session_id: str) -> None:
        with self._lock:
            if session_id in self._sessions:
                self._sessions.remove(session_id)
                if not self._sessions:
                    self._idle_since = monotonic_time()

    async def maybe_unload_idle(self, *, pressure_idle_s: float, hard_idle_s: float) -> dict[str, Any]:
        """Reclaim unused voice models through their existing native owners."""
        return await asyncio.to_thread(self._reclaim_idle, pressure_idle_s, hard_idle_s)

    def _reclaim_idle(self, pressure_idle_s: float, hard_idle_s: float) -> dict[str, Any]:
        with self._lock:
            if self._closed or self._sessions or self._reclaiming is not None:
                return {"unloaded": False, "reason": "in_use"}
            idle_since = self._idle_since
        idle_s = monotonic_time() - idle_since
        if idle_s < min(pressure_idle_s, hard_idle_s):
            return {"unloaded": False, "reason": "not_idle_enough", "idle_age_s": idle_s}
        kept = not_idle_yet(idle_s, pressure_idle_s=pressure_idle_s, hard_idle_s=hard_idle_s)
        if kept is not None:
            return kept
        with self._lock:
            if self._closed or self._sessions or self._reclaiming is not None or self._idle_since != idle_since:
                return {"unloaded": False, "reason": "in_use"}
            pending = Future()
            self._reclaiming = pending
        try:
            released = []
            for name, owner in (("asr", self._asr_backend), ("tts", self._tts)):
                if owner.status()["model_lane_owned"] and owner._release_model_lane_if_idle(reason="voice_idle_scavenge"):
                    released.append(name)
            if release_idle_address_process():
                released.append("address_reader")
            return {"unloaded": bool(released), "released": released, "idle_age_s": idle_s}
        finally:
            with self._lock:
                self._reclaiming = None
            pending.set_result(None)

    @property
    def config_identity(self) -> str:
        return self._identity

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def tts(self) -> StreamingTts:
        if self._closed:
            raise RuntimeError("voice_model_runtime_closed")
        return self._tts

    def new_asr(self) -> StreamingAsr:
        """Return isolated turn state over the shared immutable model backend."""
        if self._closed:
            raise RuntimeError("voice_model_runtime_closed")
        return StreamingAsr(
            self._config.asr,
            backend=self._asr_backend,
            owns_backend=False,
        )

    def status(self) -> dict[str, Any]:
        with self._lock:
            pinned_sessions = len(self._sessions)
            reclaiming = self._reclaiming is not None
        return {
            "schema": "aura.voice.process_model_runtime.v1",
            "config_identity": self._identity,
            "closed": self._closed,
            "pinned_sessions": pinned_sessions,
            "reclaiming": reclaiming,
            "asr": self._asr_backend.status(),
            "tts": self._tts.status(),
        }

    def shutdown(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._asr_backend.shutdown()
        self._tts.shutdown()


_RUNTIME: VoiceModelRuntime | None = None
_RUNTIME_LOCK = checked_lock("voice.model_runtime.singleton", rank=LockRank.LEAF)


def get_voice_model_runtime(config: DuplexConfig | None = None) -> VoiceModelRuntime:
    """Return the process model owner; configuration is immutable after boot."""
    global _RUNTIME
    resolved = config or DuplexConfig.load()
    identity = _config_identity(resolved)
    with _RUNTIME_LOCK:
        if _RUNTIME is not None:
            if _RUNTIME.closed:
                _RUNTIME = None
            elif _RUNTIME.config_identity != identity:
                logger.warning(
                    "Voice model configuration changed after residency; retaining the "
                    "boot-bound model runtime until process restart"
                )
            if _RUNTIME is not None:
                return _RUNTIME

        runtime = VoiceModelRuntime(resolved)
        from core.runtime.runtime_hygiene import get_runtime_hygiene

        get_runtime_hygiene().register_shutdown_resource(
            runtime,
            kind="voice_model_runtime",
            name="duplex-voice-model-runtime",
            source="core.voice.duplex.model_runtime",
            closer=runtime.shutdown,
            timeout_s=3.0,
            required=True,
            blocking=True,
        )
        _RUNTIME = runtime
        return runtime


def reset_voice_model_runtime_for_tests() -> None:
    """Release the singleton between hermetic tests."""
    global _RUNTIME
    with _RUNTIME_LOCK:
        runtime, _RUNTIME = _RUNTIME, None
    if runtime is not None:
        runtime.shutdown()


def voice_model_runtime_status() -> dict[str, Any]:
    """Inspect residency without constructing or loading the runtime."""
    with _RUNTIME_LOCK:
        runtime = _RUNTIME
    if runtime is None:
        return {
            "schema": "aura.voice.process_model_runtime.v1",
            "present": False,
            "closed": False,
        }
    return {"present": True, **runtime.status()}


__all__ = [
    "VoiceModelRuntime",
    "get_voice_model_runtime",
    "reset_voice_model_runtime_for_tests",
    "voice_model_runtime_status",
]
