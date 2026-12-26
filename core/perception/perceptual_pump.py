"""core/perception/perceptual_pump.py — Continuous Perceptual Ingestion Loop
===========================================================================
The PRIMARY driver of Aura's substrate ODE and affect system.

This is NOT context for the LLM. This is the causal grounding loop.
Real-time perceptual input (screen, mic, system telemetry) perturbs the
continuous state vector at 10 Hz BEFORE the LLM ever runs.

The pump collects a PerceptualFrame every ~100ms from all modalities,
maps it into RuntimeBody fields, feeds it through the PhenomenalEngine
to produce an ExperienceState, and injects the result into the
ContinuousSubstrate ODE.

Architecture:
  sensors → PerceptualFrame → RuntimeBody → PhenomenalEngine.step()
           → ExperienceState → ContinuousSubstrate.inject_perceptual_frame()
           → WorldState.update_from_perceptual_frame()

Everything downstream (LLM prompts, initiative scoring, speech prosody)
reads from the substrate state summary — never from raw sensors.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.container import ServiceContainer
from core.perception.multimodal_sync import (
    Calibration,
    ClaimValue,
    FusedPerceptualFrame,
    MissingReason,
    Modality,
    MultimodalSynchronizer,
    PerceptualClaim,
    PerceptualEvent,
    PrivacyClass,
    PrivacyPolicy,
)
from core.runtime.errors import record_degradation
from core.runtime.service_access import resolve_inference_gate
from core.runtime.task_ownership import create_tracked_task
from core.utils.concurrency import cancel_and_join

if TYPE_CHECKING:
    from core.phenomenal_substrate.types import RuntimeBody

logger = logging.getLogger("Aura.PerceptualPump")

_PUMP_RUNTIME_ERRORS = (
    ImportError,
    OSError,
    RuntimeError,
    AttributeError,
    TypeError,
    ValueError,
    asyncio.TimeoutError,
    # A hung osascript raises TimeoutExpired (a SubprocessError, not an
    # OSError) — it escaped every catch list and killed the whole pump
    # task during the 110GB incident. No sensor failure may end perception.
    subprocess.SubprocessError,
)

# After an AppleScript probe times out, skip subprocess-based screen
# probes for this long. A hung System Events under host load otherwise
# costs 2s of a worker thread every 500ms, forever.
def _env_float(name: str, default: float, *, minimum: float, maximum: float) -> float:
    try:
        value = float(os.environ.get(name, default))
    except (TypeError, ValueError, OverflowError):
        return default
    return max(minimum, min(maximum, value))


_SCREEN_PROBE_BACKOFF_S = _env_float(
    "AURA_PERCEPTUAL_SCREEN_PROBE_BACKOFF_S",
    60.0,
    minimum=5.0,
    maximum=300.0,
)
_SCREEN_PROBE_TIMEOUT_S = _env_float(
    "AURA_PERCEPTUAL_SCREEN_PROBE_TIMEOUT_S",
    0.75,
    minimum=0.25,
    maximum=2.0,
)
_LAST_SCREEN_PROBE_TIMEOUT_AT: float = 0.0
_SENSORY_SIDECARS = Path(__file__).resolve().parents[2]


def _read_sensor_snapshot(
    name: str, *, max_age_s: float, read_at_ns: int, mono_at_ns: int,
) -> tuple[dict[str, Any], int, int] | None:
    """Keep the acquisition time when an existing sensor snapshot is reread."""
    try:
        with (_SENSORY_SIDECARS / name).open(encoding="utf-8") as snapshot:
            written_ns = os.fstat(snapshot.fileno()).st_mtime_ns
            if not 0 <= read_at_ns - written_ns < max_age_s * 1_000_000_000:
                return None
            data = json.load(snapshot)
    except FileNotFoundError:
        return None
    if not isinstance(data, dict):
        return None
    observed_ns = data.get("observed_unix_ns", written_ns)
    if (type(observed_ns) is not int or not 0 < observed_ns <= written_ns
            or read_at_ns - observed_ns >= max_age_s * 1_000_000_000):
        return None
    observed_mono_ns = mono_at_ns - (read_at_ns - observed_ns)
    return (data, observed_ns, observed_mono_ns) if observed_mono_ns > 0 else None


def _collect_native_screen_state() -> ScreenState | None:
    """Collect foreground app/window metadata without spawning AppleScript."""

    if sys.platform != "darwin":
        return None

    state = ScreenState()
    state.timestamp = time.time()
    state.monotonic_ns = time.monotonic_ns()
    try:
        from AppKit import NSWorkspace

        app = NSWorkspace.sharedWorkspace().frontmostApplication()
        if app is not None:
            name = app.localizedName()
            if name:
                state.active_app = str(name).strip()[:120]
    except _PUMP_RUNTIME_ERRORS as exc:
        logger.debug("Native frontmost app probe unavailable: %s", exc)

    try:
        import Quartz

        options = (
            Quartz.kCGWindowListOptionOnScreenOnly
            | Quartz.kCGWindowListExcludeDesktopElements
        )
        windows = Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID) or []
        for window in windows:
            if int(window.get("kCGWindowLayer", 0) or 0) != 0:
                continue
            owner = str(window.get("kCGWindowOwnerName") or "").strip()
            title = str(window.get("kCGWindowName") or "").strip()
            if owner and not state.active_app:
                state.active_app = owner[:120]
            if title:
                state.window_title = title[:200]
            if state.active_app or state.window_title:
                break
    except _PUMP_RUNTIME_ERRORS as exc:
        logger.debug("Native frontmost window probe unavailable: %s", exc)

    if state.active_app or state.window_title:
        state.available = True
        state.source = "macos_native_window_metadata"
        state.confidence = 0.95
        state.missing_reason = None
        return state
    return None


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ScreenState:
    """What is happening on the screen right now."""
    active_app: str = ""
    window_title: str = ""
    content_hash: str = ""          # hash of OCR text (change detection)
    content_snippet: str = ""       # first 200 chars of OCR text
    screen_changed: bool = False    # did the screen change since last frame?
    change_magnitude: float = 0.0   # 0-1, how much changed
    timestamp: float = field(default_factory=lambda: time.time())
    monotonic_ns: int = field(default_factory=time.monotonic_ns)
    available: bool = False
    source: str = "screen_unavailable"
    confidence: float = 0.0
    missing_reason: MissingReason | None = MissingReason.UNAVAILABLE
    text_observed_at: float | None = None
    text_monotonic_ns: int | None = None
    text_changed: bool | None = None
    foreground_changed: bool | None = None
    app_changed: bool | None = None

    @property
    def acquisition_id(self) -> str:
        return f"perceptual_pump.screen:{self.monotonic_ns}"

    @property
    def text_acquisition_id(self) -> str:
        if self.text_observed_at is None:
            return self.acquisition_id
        return f"perceptual_pump.ocr:{self.text_observed_at}"


@dataclass
class AudioState:
    """What is happening on the mic right now."""
    rms_energy: float | None = None
    voice_activity: bool | None = None
    transcript_snippet: str = ""    # most recent speech (last ~5s, display-bounded)
    transcript_full: str = ""       # full utterance (command-fidelity, 4000-char bound)
    transcript_changed: bool = False
    timestamp: float = field(default_factory=lambda: time.time())
    monotonic_ns: int = field(default_factory=time.monotonic_ns)
    available: bool = False
    source: str = "audio_unavailable"
    confidence: float = 0.0
    missing_reason: MissingReason | None = MissingReason.UNAVAILABLE
    acquisition_id: str | None = None

    @property
    def capture_id(self) -> str:
        return self.acquisition_id or f"perceptual_pump.audio:{self.monotonic_ns}"


@dataclass
class SystemState:
    """System telemetry snapshot."""
    cpu_percent: float = 0.0
    memory_percent: float = 0.0
    thermal_pressure: float = 0.0   # 0-1
    thermal_observed: bool = False
    battery_percent: float = 100.0
    battery_charging: bool = True
    battery_observed: bool = False
    disk_io_pressure: float = 0.0   # 0-1
    timestamp: float = field(default_factory=lambda: time.time())
    monotonic_ns: int = field(default_factory=time.monotonic_ns)
    available: bool = False
    source: str = "system_unavailable"
    confidence: float = 0.0
    missing_reason: MissingReason | None = MissingReason.UNAVAILABLE

    cpu_observed: bool = True
    memory_observed: bool = True

    def observed_channels(self) -> dict[str, float]:
        if not self.available:
            return {}
        return {
            **({"cpu_percent": self.cpu_percent} if self.cpu_observed else {}),
            **({"memory_percent": self.memory_percent} if self.memory_observed else {}),
            **({"thermal": self.thermal_pressure} if self.thermal_observed else {}),
        }


    def normalized_channels(self) -> dict[str, float]:
        return {
            name: value / 100.0 if name in {"cpu_percent", "memory_percent"} else value
            for name, value in self.observed_channels().items()
        }


@dataclass
class UserState:
    """Inferred user state."""
    idle_seconds: float = 0.0
    last_interaction_type: str = ""  # "text", "voice", "mouse", "none"
    message_count: int = 0
    estimated_mood: str = "unknown"
    presence: float = 0.5           # 0 = absent, 1 = actively engaged
    timestamp: float = field(default_factory=lambda: time.time())
    monotonic_ns: int = field(default_factory=time.monotonic_ns)
    available: bool = False
    source: str = "user_state_unavailable"
    confidence: float = 0.0
    missing_reason: MissingReason | None = MissingReason.UNAVAILABLE


@dataclass
class PerceptualFrame:
    """A single 100ms snapshot of all perceptual modalities.

    This is the fundamental unit of grounded perception.
    """
    frame_id: int = 0
    screen: ScreenState = field(default_factory=ScreenState)
    audio: AudioState = field(default_factory=AudioState)
    system: SystemState = field(default_factory=SystemState)
    user: UserState = field(default_factory=UserState)
    timestamp: float = field(default_factory=lambda: time.time())
    monotonic_ns: int = field(default_factory=time.monotonic_ns)
    fusion: FusedPerceptualFrame | None = None

    def _claim(self, modality: Modality, key: str, acquisition: str) -> ClaimValue:
        belief = self.fusion.acquisition_belief(modality, key, acquisition) if self.fusion else None
        return belief.value if belief is not None else None

    @property
    def observed_voice_activity(self) -> bool | None:
        if self.fusion is None:
            return self.audio.voice_activity
        value = self._claim(Modality.AUDIO, "audio.voice_activity", self.audio.capture_id)
        return value if self.audio.available and type(value) is bool else None

    @property
    def observed_audio_energy(self) -> float | None:
        if self.fusion is None:
            return self.audio.rms_energy
        value = self._claim(Modality.AUDIO, "audio.rms_energy", self.audio.capture_id)
        return float(value) if self.audio.available and type(value) in (int, float) else None

    @property
    def observed_screen_novelty(self) -> float | None:
        if self.fusion is None:
            return self.screen.change_magnitude
        text = self._claim(Modality.TEXT, "screen.text_changed", self.screen.text_acquisition_id)
        foreground = self._claim(Modality.VISION, "screen.foreground_changed", self.screen.acquisition_id)
        if text is True and self.screen.text_changed is True:
            return 1.0
        if foreground is True:
            return 0.3
        return 0.0 if text is False or foreground is False else None

    def novelty_score(self) -> float:
        """How novel is this frame compared to baseline?"""
        screen_novelty = self.observed_screen_novelty or 0.0
        audio_novelty = 0.3 if self.observed_voice_activity else 0.0
        system_novelty = max(0.0, (self.system.cpu_percent - 50) / 50)
        return min(1.0, 0.5 * screen_novelty + 0.3 * audio_novelty + 0.2 * system_novelty)

    def threat_score(self) -> float:
        """Perceived threat level from this frame."""
        thermal = self.system.thermal_pressure
        memory = max(0.0, (self.system.memory_percent - 80) / 20)
        battery_low = max(0.0, (20 - self.system.battery_percent) / 20) if not self.system.battery_charging else 0.0
        return min(1.0, 0.4 * thermal + 0.3 * memory + 0.3 * battery_low)

    def social_signal(self) -> float:
        """Social engagement signal from this frame."""
        voice = 0.6 if self.observed_voice_activity else 0.0
        presence = self.user.presence
        recency = max(0.0, 1.0 - self.user.idle_seconds / 300.0)  # decays over 5 min
        return min(1.0, 0.4 * voice + 0.3 * presence + 0.3 * recency)

    def epistemic_uncertainty(self) -> float:
        """Uncertainty produced by missing, stale, or contradictory evidence."""
        if self.fusion is None:
            return 0.5
        return self.fusion.uncertainty


# ---------------------------------------------------------------------------
# Sensor collectors — each one reads from available hardware/services
# ---------------------------------------------------------------------------

def _collect_screen_state(prev_hash: str) -> ScreenState:
    """Collect screen state from available sources.

    Tries (in order): ScreenObserver JSON, AppleScript, fallback.
    """
    state = _collect_native_screen_state() or ScreenState()
    read_at_ns = time.time_ns()
    now = read_at_ns / 1_000_000_000
    state.timestamp = now
    state.monotonic_ns = time.monotonic_ns()
    if (state.active_app or state.window_title) and not state.available:
        state.available = True
        state.source = "native_window_metadata"
        state.confidence = 0.90
        state.missing_reason = None

    # 1. Get active app and window title via native macOS APIs first. AppleScript
    # is a governed fallback for hosts without PyObjC/Quartz, not the hot path.
    global _LAST_SCREEN_PROBE_TIMEOUT_AT
    probe_allowed = (now - _LAST_SCREEN_PROBE_TIMEOUT_AT) >= _SCREEN_PROBE_BACKOFF_S
    try:
        if probe_allowed and not state.active_app:
            from core.runtime.subprocess_gateway import get_subprocess_gateway
            gw = get_subprocess_gateway()

            # Active app name
            result = gw.run(
                ["osascript", "-e",
                 'tell application "System Events" to get name of first application process whose frontmost is true'],
                capture_output=True, timeout=_SCREEN_PROBE_TIMEOUT_S, read_only=True, source="perceptual_pump.screen.app",
                accelerator_capability="none",
            )
            if result.returncode == 0 and result.stdout:
                state.active_app = result.stdout.strip()
                state.available = True
                state.source = "macos_applescript_window_metadata"
                state.confidence = 0.85
                state.missing_reason = None

            # Window title
            if state.active_app:
                result = gw.run(
                    ["osascript", "-e",
                     f'tell application "System Events" to get name of front window of process "{state.active_app}"'],
                    capture_output=True, timeout=_SCREEN_PROBE_TIMEOUT_S, read_only=True, source="perceptual_pump.screen.title",
                    accelerator_capability="none",
                )
                if result.returncode == 0 and result.stdout:
                    state.window_title = result.stdout.strip()[:200]
    except subprocess.SubprocessError as e:
        _LAST_SCREEN_PROBE_TIMEOUT_AT = time.time()
        record_degradation(
            "perceptual_pump.screen",
            e,
            severity="warning",
            action=f"screen probe unavailable; backed off AppleScript for {_SCREEN_PROBE_BACKOFF_S:.0f}s",
            enforce_failure_policy=False,
        )
        logger.debug(
            "Screen probe timed out; backing off AppleScript for %.0fs: %s",
            _SCREEN_PROBE_BACKOFF_S,
            e,
        )
    except (OSError, RuntimeError, AttributeError, TypeError, ValueError) as e:
        record_degradation(
            "perceptual_pump.screen",
            e,
            severity="warning",
            action="screen probe unavailable; continuing without active-window telemetry",
            enforce_failure_policy=False,
        )
        logger.debug("Screen state AppleScript probe failed: %s", e)

    # 2. Screen content from ScreenObserver JSON (if vision service is running)
    try:
        snapshot = _read_sensor_snapshot(
            "sensory_vision.json", max_age_s=15, read_at_ns=read_at_ns, mono_at_ns=state.monotonic_ns,
        )
        if snapshot is not None:
            data, observed_ns, monotonic_ns = snapshot
            text = str(data.get("text") or data.get("ocr_text") or "")
            if text:
                state.content_snippet = text[:200]
                state.content_hash = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]
                state.text_observed_at = observed_ns / 1_000_000_000
                state.text_monotonic_ns = monotonic_ns
    except (OSError, ValueError, TypeError) as e:
        record_degradation("perceptual_pump.screen_ocr", e)

    # 3. Change detection
    if prev_hash and state.content_hash:
        state.text_changed = state.content_hash != prev_hash
        state.screen_changed = state.text_changed
        state.change_magnitude = 1.0 if state.screen_changed else 0.0
    elif state.active_app:
        # Even without OCR, app switch counts as change
        state.screen_changed = True
        state.change_magnitude = 0.3

    return state


def _collect_audio_state() -> AudioState:
    """Collect audio state from available sources."""
    state = AudioState()
    read_at_ns = time.time_ns()
    state.timestamp = read_at_ns / 1_000_000_000
    state.monotonic_ns = time.monotonic_ns()

    # Read from audio service JSON (if running)
    try:
        snapshot = _read_sensor_snapshot(
            "sensory_audio.json", max_age_s=8, read_at_ns=read_at_ns, mono_at_ns=state.monotonic_ns,
        )
        if snapshot is not None:
            data, observed_ns, monotonic_ns = snapshot
            status = data.get("status")
            if status not in (None, "listening", "active", "audio_detected_transcription_unavailable",
                              "audio_detected_empty_transcript"):
                return state
            energy = data.get("rms", data.get("energy"))
            voice = data.get("vad", data.get("speech_detected"))
            transcript = data.get("transcript") or data.get("text") or ""
            if (energy is not None and (type(energy) not in (float, int) or not math.isfinite(energy))
                    or voice is not None and type(voice) is not bool or not isinstance(transcript, str)):
                return state
            if energy is None and voice is None and not transcript.strip():
                return state
            state.available = True
            state.source = "sensory_audio_sidecar"
            state.confidence = 0.78
            state.missing_reason = None
            state.timestamp = observed_ns / 1_000_000_000
            state.monotonic_ns = monotonic_ns
            state.acquisition_id = f"perceptual_pump.audio:{observed_ns}"
            state.rms_energy = min(1.0, max(0.0, energy)) if energy is not None else None
            state.voice_activity = voice
            if transcript.strip():
                state.transcript_snippet = transcript.strip()[-200:]
                # Command fidelity: the wake-word lane consumes the full
                # utterance; the 200-char display snippet destroyed long
                # spoken commands when it overwrote last_voice_transcript.
                state.transcript_full = transcript.strip()[:4000]
                state.transcript_changed = True
    except (OSError, ValueError, TypeError, OverflowError) as e:
        record_degradation("perceptual_pump.audio", e)

    return state


def _collect_system_state() -> SystemState:
    """Collect system telemetry."""
    state = SystemState()
    state.timestamp = time.time()
    state.monotonic_ns = time.monotonic_ns()

    try:
        from core.runtime import resource_psutil as psutil
        from core.runtime.resource_observation import get_resource_observer

        compute = get_resource_observer().compute()
        mem = psutil.virtual_memory()
        state.cpu_observed = bool(compute.cpu_percent_readable)
        state.memory_observed = bool(mem.observation_available)
        if state.cpu_observed:
            state.cpu_percent = compute.cpu_percent
        if state.memory_observed:
            state.memory_percent = mem.percent
        state.available = state.cpu_observed or state.memory_observed
        state.source = "resource_psutil"
        if state.available:
            state.confidence = 0.98
            state.missing_reason = None
        battery = psutil.sensors_battery()
        if battery:
            state.battery_percent = battery.percent
            state.battery_charging = battery.power_plugged or False
            state.battery_observed = True

        # Thermal
        try:
            temps = psutil.sensors_temperatures()
        # not a failure: a host with no temperature sensors reports none.
        except (AttributeError, OSError, RuntimeError, ValueError):
            temps = None
        if temps:
            max_temp = max(
                (t.current for sensors in temps.values() for t in sensors),
                default=0.0,
            )
            state.thermal_pressure = min(1.0, max(0.0, (max_temp - 60) / 40))
            state.thermal_observed = True
        else:
            # macOS fallback via SubstrateMonitor
            try:
                from core.resilience.substrate_monitor import SubstrateMonitor
                _level, pressure, source = SubstrateMonitor().thermal()
                state.thermal_pressure = pressure
                state.thermal_observed = bool(source and source != "blind")
            except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug(
                    "thermal pressure is unreadable and reads as zero (%s: %s)",
                    type(exc).__name__,
                    exc,
                )
                state.thermal_pressure = 0.0

        # Disk I/O
        try:
            disk = psutil.disk_io_counters()
            if disk:
                # Rough heuristic: busy_time / elapsed. Not perfect but directional.
                state.disk_io_pressure = min(1.0, max(0.0,
                    getattr(disk, 'busy_time', 0) / max(1, state.timestamp) / 1000.0))
        except (AttributeError, RuntimeError) as exc:
            logger.debug(
                "disk counters are unreadable, so disk pressure is left as it was (%s: %s)",
                type(exc).__name__,
                exc,
            )

    except ImportError as exc:
        logger.debug(
            "psutil is absent, so the system readings stay at their defaults (%s: %s)",
            type(exc).__name__,
            exc,
        )
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as e:
        record_degradation("perceptual_pump.system", e)

    return state


def _collect_user_state() -> UserState:
    """Collect inferred user state from WorldState."""
    state = UserState()
    state.timestamp = time.time()
    state.monotonic_ns = time.monotonic_ns()

    try:
        ws = ServiceContainer.get("world_state", default=None)
        if ws:
            state.available = True
            state.source = "world_state_activity_model"
            state.confidence = 0.70
            state.missing_reason = None
            state.idle_seconds = ws.user_idle_seconds
            state.message_count = ws.user_message_count
            state.estimated_mood = ws.estimated_user_mood

            # Presence: decays over 5 minutes of idle
            if state.idle_seconds < 30:
                state.presence = 1.0
            elif state.idle_seconds < 300:
                state.presence = max(0.1, 1.0 - state.idle_seconds / 300.0)
            else:
                state.presence = 0.1

            # Interaction type heuristic
            if state.idle_seconds < 5:
                state.last_interaction_type = "text"
            elif state.idle_seconds < 60:
                state.last_interaction_type = "recent"
            else:
                state.last_interaction_type = "none"
    except (ImportError, AttributeError, RuntimeError) as e:
        record_degradation("perceptual_pump.user", e)

    return state


# ---------------------------------------------------------------------------
# RuntimeBody mapping
# ---------------------------------------------------------------------------

def frame_to_runtime_body(frame: PerceptualFrame) -> RuntimeBody:
    """Map a PerceptualFrame into RuntimeBody fields for the phenomenal engine.

    This is where physical-world perception becomes interoceptive state.
    """
    from core.phenomenal_substrate.types import RuntimeBody

    # Energy: inversely proportional to system load
    energy = max(0.1, 1.0 - 0.4 * (frame.system.cpu_percent / 100.0)
                 - 0.3 * (frame.system.memory_percent / 100.0)
                 - 0.3 * frame.system.thermal_pressure)

    # Continuity: stable when screen hasn't changed dramatically
    screen_novelty = frame.observed_screen_novelty or 0.0
    continuity = max(0.2, 1.0 - 0.6 * screen_novelty)

    # Agency: high when system is responsive and user is present
    agency = max(0.2, 0.4 + 0.3 * (1.0 - frame.system.cpu_percent / 100.0)
                 + 0.3 * frame.user.presence)

    # Safety: inversely proportional to threat score
    safety = max(0.1, 1.0 - frame.threat_score())

    # Social contact: driven by voice activity and user presence
    social = frame.social_signal()

    # Novelty: from screen changes and new audio
    novelty = frame.novelty_score()

    # Uncertainty: high when screen content is unfamiliar or changing rapidly
    uncertainty = min(0.9, 0.2 + 0.5 * screen_novelty
                      + 0.3 * (1.0 - frame.user.presence))
    if frame.fusion is not None:
        uncertainty = max(uncertainty, frame.fusion.uncertainty)

    # Compute pressure: direct from CPU
    compute_pressure = frame.system.cpu_percent / 100.0

    # Memory pressure: direct from RAM
    memory_pressure = frame.system.memory_percent / 100.0

    # Error pressure: thermal + low battery
    error_pressure = max(0.0,
        0.5 * frame.system.thermal_pressure
        + 0.5 * max(0.0, (20 - frame.system.battery_percent) / 20)
            if not frame.system.battery_charging else 0.0)

    return RuntimeBody(
        energy=min(1.0, max(0.0, energy)),
        continuity=min(1.0, max(0.0, continuity)),
        agency=min(1.0, max(0.0, agency)),
        safety=min(1.0, max(0.0, safety)),
        social_contact=min(1.0, max(0.0, social)),
        novelty=min(1.0, max(0.0, novelty)),
        uncertainty=min(1.0, max(0.0, uncertainty)),
        compute_pressure=min(1.0, max(0.0, compute_pressure)),
        memory_pressure=min(1.0, max(0.0, memory_pressure)),
        error_pressure=min(1.0, max(0.0, error_pressure)),
        screen_novelty=screen_novelty,
        audio_energy=frame.observed_audio_energy or 0.0,
        voice_present=frame.observed_voice_activity is True,
        foreground_app_familiar=0.8 if frame.screen.active_app else 0.2,
    )


# ---------------------------------------------------------------------------
# The Pump
# ---------------------------------------------------------------------------

class PerceptualPump:
    """Continuous 10 Hz perceptual loop — the PRIMARY substrate driver.

    This replaces text-only context as the dominant input to Aura's
    inner state. Real-world changes perturb her continuous state vector
    at 10 Hz BEFORE the LLM sees anything.

    Architecture:
        sensors → PerceptualFrame → RuntimeBody
        → PhenomenalEngine.step() → ExperienceState
        → ContinuousSubstrate.inject_perceptual_frame()
        → WorldState.update_from_perceptual_frame()
    """

    PUMP_HZ = 10.0
    PUMP_DT = 1.0 / PUMP_HZ

    # Not every collector runs every tick (to save CPU)
    SCREEN_EVERY_N = 5      # every 500ms (AppleScript is slow)
    AUDIO_EVERY_N = 2       # every 200ms
    SYSTEM_EVERY_N = 10     # every 1s
    USER_EVERY_N = 5        # every 500ms

    # Substrate injection rate (can be lower than perception rate)
    SUBSTRATE_INJECT_EVERY_N = 2  # every 200ms
    #: How many transactions in a row may miss the budget before it stops
    #: being backpressure. One the next transaction recovers from costs this
    #: frame's freshness; a run means the substrate is not keeping up and the
    #: freshness gates downstream begin reading stale.
    SUBSTRATE_OVERRUNS_BEFORE_A_WARNING = 3

    def __init__(self, *, collect_ambient: bool = True) -> None:
        self.running = False
        self._collect_ambient = collect_ambient
        self._task: asyncio.Task | None = None
        self._frame_count: int = 0
        self._last_screen_hash: str = ""
        self._latest_frame: PerceptualFrame | None = None
        self._frame_history: deque[PerceptualFrame] = deque(maxlen=100)
        self._synchronizer = MultimodalSynchronizer()
        self._sensor_sequences: dict[str, int] = {}
        self._last_sensor_acquisitions: dict[Modality, str] = {}
        self._last_world_event_ids: dict[Modality, str] = {}
        self._published_fused_beliefs: set[str] = set()
        self._published_screen_fields: dict[str, str] = {}
        self._published_voice_activity_at = 0.0
        self._last_device_injection = 0
        self._regular_device_sample_ns = 0
        self._device_confirmation_pending = 0
        self._device_confirmation_attempted_ns = 0
        self._last_device_confirmation: dict[str, Any] | None = None
        self._device_confirmations = 0
        self._substrate_executor: ThreadPoolExecutor | None = None
        self._substrate_worker_active: bool = False
        self._substrate_worker_thread: str | None = None
        self._substrate_injection_last_ms: float = 0.0
        self._substrate_injection_max_ms: float = 0.0
        self._substrate_injection_overruns: int = 0
        self._substrate_injection_overrun_streak: int = 0

        # Cached sub-states (updated at different rates)
        self._screen: ScreenState = ScreenState()
        self._audio: AudioState = AudioState()
        self._system: SystemState = SystemState()
        self._user: UserState = UserState()

        # Stats
        self._frames_produced: int = 0
        self._substrate_injections: int = 0
        self._errors: int = 0
        self._started_at: float = 0.0

    async def start(self, *, collect_ambient: bool | None = None) -> None:
        """Start the perceptual pump."""
        if collect_ambient is not None:
            self._collect_ambient = collect_ambient
        if self.running and self._task is not None and not self._task.done():
            return
        if self._substrate_executor is None:
            self._substrate_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="AuraPerceptualSubstrate",
            )
        self.running = True
        self._started_at = time.time()
        if ServiceContainer.get("perceptual_pump", default=None) is not self:
            ServiceContainer.register_instance("perceptual_pump", self, required=False)
        ServiceContainer.register_instance(
            "multimodal_synchronizer",
            self._synchronizer,
            required=False,
        )
        self._task = create_tracked_task(
            self._pump_loop(),
            name="Aura.PerceptualPump",
        )
        logger.info(
            "PerceptualPump ONLINE — %.0f Hz target (ambient collection=%s, system every %d ticks)",
            self.PUMP_HZ, self._collect_ambient, self.SYSTEM_EVERY_N,
        )

    async def stop(self) -> None:
        """Stop the perceptual pump."""
        self.running = False
        if self._task and not self._task.done():
            await cancel_and_join(self._task, owner="core.perception.perceptual_pump")
        self._task = None
        self._regular_device_sample_ns = 0
        self._device_confirmation_pending = 0
        executor = self._substrate_executor
        self._substrate_executor = None
        if executor is not None:
            await asyncio.to_thread(
                executor.shutdown,
                wait=True,
                cancel_futures=True,
            )
        self._substrate_worker_active = False
        logger.info(
            "PerceptualPump OFFLINE — produced %d frames, %d substrate injections, %d errors",
            self._frames_produced, self._substrate_injections, self._errors,
        )

    @property
    def latest_frame(self) -> PerceptualFrame | None:
        """The most recent perceptual frame."""
        return self._latest_frame

    def heartbeat_sensory_observations(self) -> dict[str, float]:
        """Offer the heartbeat current readings from the running ambient pump."""
        frame = self.latest_frame
        now = time.monotonic_ns()
        freshness_ns = 2_000_000_000
        if (not self.running or not self._collect_ambient or frame is None or frame.fusion is None
                or not 0 <= now - frame.monotonic_ns <= freshness_ns):
            return {}
        readings = {"uncertainty": frame.epistemic_uncertainty()}
        if frame.observed_screen_novelty is not None or frame.observed_voice_activity is not None:
            readings["novelty"] = frame.novelty_score()
        if frame.user.available and 0 <= now - frame.user.monotonic_ns <= freshness_ns:
            readings["social_contact"] = frame.social_signal()
        return {name: value for name, value in readings.items() if 0 <= value <= 1}

    def get_status(self) -> dict[str, Any]:
        """Pump status for dashboards."""
        synchronizer_status = dict(self._synchronizer.get_status())
        synchronizer_status.pop("latest", None)
        world_model = ServiceContainer.peek("unified_world_model", default=None)
        device = world_model.query("device_prediction")["result"] if world_model is not None else None
        return {
            "running": self.running and self._task is not None and not self._task.done(),
            "direct_ambient_collection": self._collect_ambient,
            "frames_produced": self._frames_produced,
            "substrate_injections": self._substrate_injections,
            "device_injection_age_s": (
                round(max(0.0, (time.monotonic_ns() - self._last_device_injection) / 1e9), 3)
                if self._last_device_injection else None
            ),
            "errors": self._errors,
            "uptime_s": round(time.time() - self._started_at, 1) if self._started_at else 0,
            "latest_frame": {
                "active_app": self._screen.active_app,
                "window_title_available": bool(self._screen.window_title),
                "voice_activity": self._audio.voice_activity,
                "cpu": round(self._system.cpu_percent, 1),
                "user_presence": round(self._user.presence, 2),
            } if self._latest_frame else None,
            "fusion": (
                self._latest_frame.fusion.to_status()
                if self._latest_frame is not None and self._latest_frame.fusion is not None
                else None
            ),
            "synchronizer": synchronizer_status,
            "device_prediction": device,
            "device_confirmation": {
                "count": self._device_confirmations,
                "pending_sample_ns": self._device_confirmation_pending or None,
                "last_observation": self._last_device_confirmation,
            },
            "causal_consumers": [
                "phenomenal_engine",
                "conscious_substrate",
                "world_state_beliefs",
                "cognitive_situation",
                "task_planning",
            ],
            "pump_hz": self.PUMP_HZ,
            "substrate_worker": {
                "owner": "dedicated_single_worker",
                "active": self._substrate_worker_active,
                "thread": self._substrate_worker_thread,
                "ordered": True,
                "last_ms": round(self._substrate_injection_last_ms, 3),
                "max_ms": round(self._substrate_injection_max_ms, 3),
                "overruns": self._substrate_injection_overruns,
                "overrun_streak": self._substrate_injection_overrun_streak,
                "budget_ms": round(
                    self.PUMP_DT * self.SUBSTRATE_INJECT_EVERY_N * 1000.0,
                    3,
                ),
            },
        }

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    async def _pump_loop(self) -> None:
        """The main 10 Hz perceptual ingestion loop."""
        try:
            while self.running:
                tick_start = time.time()
                try:
                    await self._tick()
                except asyncio.CancelledError:
                    raise
                except _PUMP_RUNTIME_ERRORS as e:
                    self._errors += 1
                    record_degradation("perceptual_pump", e)
                    if self._errors % 50 == 1:
                        logger.warning("PerceptualPump tick error #%d: %s", self._errors, e)

                # Maintain target rate
                elapsed = time.time() - tick_start
                sleep_time = max(0.01, self.PUMP_DT - elapsed)
                await asyncio.sleep(sleep_time)

        except asyncio.CancelledError:
            raise
        except _PUMP_RUNTIME_ERRORS as e:
            record_degradation("perceptual_pump", e)
            logger.error("PerceptualPump loop crashed: %s", e)
            self.running = False

    def _cognitive_load_throttle_active(self) -> bool:
        """Perception yields to cognition.

        While foreground inference owns the machine or memory is tight,
        the subprocess-spawning sensors (AppleScript probes) slow down to
        a crawl instead of competing for a starved host. Attention
        narrows under load; it does not flail.
        """
        try:
            gate = resolve_inference_gate()
            used_lightweight_probe = False
            for probe_name in ("_foreground_user_turn_active", "_foreground_owner_active"):
                probe = getattr(gate, probe_name, None)
                if callable(probe):
                    used_lightweight_probe = True
                    if bool(probe()):
                        return True
            if not used_lightweight_probe and gate and hasattr(gate, "get_conversation_status"):
                lane = gate.get_conversation_status() or {}
                if lane.get("foreground_owned") or int(lane.get("active_generations", 0) or 0) > 0:
                    return True
        except (ImportError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
            logger.debug(
                "the inference gate would not say whether a person is waiting (%s: %s)",
                type(exc).__name__,
                exc,
            )
        return float(getattr(self._system, "memory_percent", 0.0) or 0.0) >= 85.0

    # While throttled, screen/user sensors run 10x slower (every 5s).
    THROTTLED_MULTIPLIER = 10

    def _next_sensor_sequence(self, source: str) -> int:
        sequence = self._sensor_sequences.get(source, 0) + 1
        self._sensor_sequences[source] = sequence
        return sequence

    def _ingest_event(
        self,
        *,
        modality: Modality,
        source: str,
        observed_at: float,
        observed_monotonic_ns: int,
        summary: str,
        confidence: float,
        claims: tuple[PerceptualClaim, ...] = (),
        missing_reason: MissingReason | None = None,
        calibration_status: str = "unknown",
        calibration_reliability: float = 0.5,
        privacy: PrivacyPolicy | None = None,
        provenance: tuple[str, ...] = (),
        quality_flags: tuple[str, ...] = (),
        acquisition_id: str | None = None,
    ) -> None:
        if acquisition_id is not None and self._last_sensor_acquisitions.get(modality) == acquisition_id:
            return
        sequence_source = f"{source}:{modality.value}"
        sequence = self._next_sensor_sequence(sequence_source)
        source_id = hashlib.sha256(source.encode("utf-8", errors="replace")).hexdigest()
        calibration_state = (
            "valid"
            if calibration_status == "valid"
            else "failed"
            if calibration_status == "failed"
            else "expired"
            if calibration_status == "expired"
            else "unknown"
        )
        event = PerceptualEvent(
            event_id=f"{modality.value}:{sequence}:{observed_monotonic_ns}:{source_id}",
            modality=modality,
            source=source[:160],
            sequence=sequence,
            observed_at=observed_at,
            observed_monotonic_ns=observed_monotonic_ns,
            summary=summary[:320],
            confidence=0.0 if missing_reason is not None else max(0.0, min(1.0, confidence)),
            claims=() if missing_reason is not None else claims,
            calibration=Calibration(
                calibration_id=f"runtime:{source[:140]}",
                status=calibration_state,
                reliability=max(0.0, min(1.0, calibration_reliability)),
            ),
            provenance=provenance[:16],
            privacy=privacy or PrivacyPolicy(),
            missing_reason=missing_reason,
            quality_flags=quality_flags[:16],
            acquisition_id=acquisition_id,
        )
        if self._synchronizer.ingest(event).accepted and acquisition_id is not None:
            self._last_sensor_acquisitions[modality] = acquisition_id

    def _ingest_screen_state(self, state: ScreenState) -> None:
        missing = state.missing_reason if not state.available else None
        screen_claims = (
            PerceptualClaim("screen.active_app", state.active_app, state.confidence),
            PerceptualClaim("screen.window_title", state.window_title, state.confidence * 0.9),
            PerceptualClaim("screen.foreground_changed", state.foreground_changed, 0.95),
            PerceptualClaim("screen.app_changed", state.app_changed, 0.95),
        )
        self._ingest_event(
            modality=Modality.VISION,
            source=state.source,
            observed_at=state.timestamp,
            observed_monotonic_ns=state.monotonic_ns,
            summary="screen metadata observed" if state.available else "screen metadata unavailable",
            confidence=state.confidence,
            claims=screen_claims,
            missing_reason=missing,
            calibration_reliability=0.90,
            privacy=PrivacyPolicy(
                classification=PrivacyClass.PRIVATE,
                retention="none",
                redacted=True,
            ),
            provenance=("perceptual_pump.screen", state.source),
            acquisition_id=state.acquisition_id,
        )
        spatial_claims = (
            PerceptualClaim("spatial.foreground_app", state.active_app, state.confidence),
            PerceptualClaim("spatial.window_title", state.window_title, state.confidence * 0.9),
        )
        self._ingest_event(
            modality=Modality.SPATIAL,
            source=state.source,
            observed_at=state.timestamp,
            observed_monotonic_ns=state.monotonic_ns,
            summary="desktop spatial focus observed" if state.available else "desktop spatial focus unavailable",
            confidence=state.confidence,
            claims=spatial_claims,
            missing_reason=missing,
            calibration_reliability=0.85,
            privacy=PrivacyPolicy(
                classification=PrivacyClass.PRIVATE,
                retention="none",
                redacted=True,
            ),
            provenance=("perceptual_pump.spatial", state.source),
            acquisition_id=state.acquisition_id,
        )
        if state.content_hash and (state.text_observed_at is not None or state.available):
            sidecar_text = state.text_observed_at is not None
            self._ingest_event(
                modality=Modality.TEXT,
                source="screen_observer_ocr" if sidecar_text else f"{state.source}:ocr",
                observed_at=state.text_observed_at if sidecar_text else state.timestamp,
                observed_monotonic_ns=state.text_monotonic_ns or state.monotonic_ns,
                summary="redacted screen text digest observed",
                confidence=0.75 if sidecar_text else min(state.confidence, 0.75),
                claims=(
                    PerceptualClaim("screen.text_digest", state.content_hash, 0.75),
                    PerceptualClaim("screen.text_changed", state.text_changed, 0.90),
                ),
                calibration_reliability=0.75,
                privacy=PrivacyPolicy(
                    classification=PrivacyClass.SENSITIVE,
                    retention="none",
                    redacted=True,
                ),
                provenance=("perceptual_pump.screen_ocr_digest",),
                acquisition_id=state.text_acquisition_id,
            )

    def _ingest_audio_state(self, state: AudioState) -> None:
        acquisition = state.capture_id
        claims = []
        if state.voice_activity is not None:
            claims.append(PerceptualClaim("audio.voice_activity", state.voice_activity, 0.92))
        if state.rms_energy is not None:
            claims.append(PerceptualClaim("audio.rms_energy", round(state.rms_energy, 6), 0.85))
        missing = None if state.available and claims else (state.missing_reason or MissingReason.NOT_OBSERVED)
        self._ingest_event(
            modality=Modality.AUDIO,
            source=state.source,
            observed_at=state.timestamp,
            observed_monotonic_ns=state.monotonic_ns,
            summary="acoustic measurements observed" if missing is None else "acoustic measurements unavailable",
            confidence=state.confidence,
            claims=tuple(claims),
            missing_reason=missing,
            calibration_reliability=0.78,
            privacy=PrivacyPolicy(
                classification=PrivacyClass.PRIVATE,
                retention="none",
                redacted=True,
            ),
            provenance=("perceptual_pump.audio", state.source),
            acquisition_id=acquisition,
        )
        transcript = state.transcript_full or state.transcript_snippet
        if state.available and transcript:
            transcript_digest = hashlib.sha256(
                transcript.encode("utf-8", errors="ignore")
            ).hexdigest()[:24]
            self._ingest_event(
                modality=Modality.SPEECH,
                source=f"{state.source}:transcript",
                observed_at=state.timestamp,
                observed_monotonic_ns=state.monotonic_ns,
                summary="redacted speech transcript digest observed",
                confidence=min(state.confidence, 0.75),
                claims=(
                    PerceptualClaim("speech.transcript_available", True, 0.95),
                    PerceptualClaim("speech.transcript_digest", transcript_digest, 0.75),
                ),
                calibration_reliability=0.72,
                privacy=PrivacyPolicy(
                    classification=PrivacyClass.SENSITIVE,
                    retention="none",
                    redacted=True,
                ),
                provenance=("perceptual_pump.speech_digest", state.source),
                quality_flags=("audio_transcript_not_visual_speech",),
                acquisition_id=acquisition,
            )

    def _ingest_system_state(self, state: SystemState) -> None:
        missing = state.missing_reason if not state.available else None
        acquisition = f"perceptual_pump.system:{state.monotonic_ns}"
        device_claims = []
        if state.cpu_observed:
            device_claims.append(PerceptualClaim("device.cpu_percent", round(state.cpu_percent, 4), 0.98))
        if state.memory_observed:
            device_claims.append(PerceptualClaim("device.memory_percent", round(state.memory_percent, 4), 0.98))
        if self._collect_ambient or state.battery_observed:
            device_claims.extend((
                PerceptualClaim("device.battery_percent", round(state.battery_percent, 4), 0.95),
                PerceptualClaim("device.battery_charging", state.battery_charging, 0.95),
            ))
        self._ingest_event(
            modality=Modality.DEVICE,
            source=state.source,
            observed_at=state.timestamp,
            observed_monotonic_ns=state.monotonic_ns,
            summary="device telemetry observed" if state.available else "device telemetry unavailable",
            confidence=state.confidence,
            claims=tuple(device_claims),
            missing_reason=missing,
            calibration_status="valid" if state.available else "unknown",
            calibration_reliability=0.98,
            privacy=PrivacyPolicy(
                classification=PrivacyClass.PRIVATE,
                retention="none",
                redacted=True,
            ),
            provenance=("perceptual_pump.device", state.source),
            acquisition_id=acquisition,
        )
        body_claims = []
        if state.cpu_observed:
            body_claims.append(PerceptualClaim("body.compute_pressure", round(state.cpu_percent / 100.0, 6), 0.95))
        if state.memory_observed:
            body_claims.append(PerceptualClaim("body.memory_pressure", round(state.memory_percent / 100.0, 6), 0.95))
        if self._collect_ambient or state.thermal_observed:
            body_claims.append(PerceptualClaim("body.thermal_pressure", round(state.thermal_pressure, 6), 0.80))
        self._ingest_event(
            modality=Modality.BODY,
            source=f"{state.source}:interoception",
            observed_at=state.timestamp,
            observed_monotonic_ns=state.monotonic_ns,
            summary="runtime body telemetry observed" if state.available else "runtime body telemetry unavailable",
            confidence=state.confidence,
            claims=tuple(body_claims),
            missing_reason=missing,
            calibration_status="valid" if state.available else "unknown",
            calibration_reliability=0.95,
            privacy=PrivacyPolicy(
                classification=PrivacyClass.PRIVATE,
                retention="none",
                redacted=True,
            ),
            provenance=("perceptual_pump.body", state.source),
            acquisition_id=acquisition,
        )

    async def _tick(self) -> None:
        """One pump tick: collect sensors, build frame, inject into substrate."""
        self._frame_count += 1
        n = self._frame_count

        throttled = self._collect_ambient and self._cognitive_load_throttle_active()
        screen_every = self.SCREEN_EVERY_N * (self.THROTTLED_MULTIPLIER if throttled else 1)
        user_every = self.USER_EVERY_N * (self.THROTTLED_MULTIPLIER if throttled else 1)
        # Collect from each modality at its configured rate
        # These run in a thread to avoid blocking the event loop
        if self._collect_ambient and n % screen_every == 0:
            previous_screen = self._screen
            screen = await asyncio.to_thread(_collect_screen_state, self._last_screen_hash)
            if screen.active_app and previous_screen.active_app:
                screen.app_changed = screen.active_app != previous_screen.active_app
                screen.foreground_changed = screen.app_changed or bool(
                    screen.window_title and previous_screen.window_title
                    and screen.window_title != previous_screen.window_title
                )
            screen.screen_changed = bool(screen.text_changed or screen.foreground_changed)
            screen.change_magnitude = 1.0 if screen.text_changed else 0.3 if screen.foreground_changed else 0.0
            self._screen = screen
            self._last_screen_hash = screen.content_hash or self._last_screen_hash
            self._ingest_screen_state(screen)

        if self._collect_ambient and n % self.AUDIO_EVERY_N == 0:
            self._audio = await asyncio.to_thread(_collect_audio_state)
            self._ingest_audio_state(self._audio)

        regular_device_sample = n == 1 or n % self.SYSTEM_EVERY_N == 0
        # A nominal acquisition is due regardless of workspace attention.
        # Hold the request for an off-cadence acquisition, and bind that
        # acquisition to the request that was present before it started.
        confirming = 0 if regular_device_sample else self._device_confirmation_pending
        if regular_device_sample or confirming:
            sample = await asyncio.to_thread(_collect_system_state)
            self._system = sample
            self._ingest_system_state(self._system)
            self._observe_device_field(sample)
            if confirming:
                self._device_confirmation_pending = 0
                self._device_confirmation_attempted_ns = confirming
                if sample.available and sample.monotonic_ns > confirming:
                    self._device_confirmations += 1
                    self._last_device_confirmation = {
                        "rechecked_sample_ns": confirming, "observed_sample_ns": sample.monotonic_ns,
                        "source": sample.source, "readings": sample.observed_channels(),
                    }
            if regular_device_sample:
                self._regular_device_sample_ns = sample.monotonic_ns
                self._observe_device_dynamics(sample)

        if self._collect_ambient and n % user_every == 0:
            self._user = await asyncio.to_thread(_collect_user_state)

        # Build the frame
        frame_timestamp = time.time()
        frame_monotonic_ns = time.monotonic_ns()
        fusion = self._synchronizer.fuse(
            f"perceptual-{self._frames_produced}-{frame_monotonic_ns}",
            anchor_monotonic_ns=frame_monotonic_ns,
            emitted_at=frame_timestamp,
        )
        frame = PerceptualFrame(
            frame_id=self._frames_produced,
            screen=self._screen,
            audio=self._audio,
            system=self._system,
            user=self._user,
            timestamp=frame_timestamp,
            monotonic_ns=frame_monotonic_ns,
            fusion=fusion,
        )
        self._latest_frame = frame
        self._frame_history.append(frame)
        self._frames_produced += 1

        # Inject into substrate at its configured rate
        if n % self.SUBSTRATE_INJECT_EVERY_N == 0 and (
            self._collect_ambient or (
                frame.system.available and fusion.has_usable(Modality.DEVICE)
                and frame.system.monotonic_ns > self._last_device_injection
            )
        ):
            await self._inject_into_substrate(frame)

        # Update WorldState with perceptual data (every tick)
        self._update_world_state(frame)

        try:
            from core.runtime.timescale_bridge import get_timescale_bridge

            get_timescale_bridge().ingest_perceptual_frame(frame)
        except _PUMP_RUNTIME_ERRORS as e:
            record_degradation(
                "perceptual_pump.timescale_bridge",
                e,
                severity="warning",
                action="continued perceptual pump without timescale observation bridge",
                enforce_failure_policy=False,
            )

    async def _inject_into_substrate(self, frame: PerceptualFrame) -> None:
        """Map frame → RuntimeBody → PhenomenalEngine → Substrate.

        This is the causal grounding path. The substrate ODE state is
        directly perturbed by physical-world perception. The complete
        phenomenal/substrate transaction runs on one dedicated worker so
        expensive NumPy/Torch work cannot block the kernel event loop and
        successive frames cannot reorder their causal effects.
        """
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            self._substrate_executor,
            self._inject_into_substrate_sync,
            frame,
        )

    def _inject_into_substrate_sync(self, frame: PerceptualFrame) -> None:
        """Execute one ordered perceptual-to-substrate transaction."""
        started = time.perf_counter()
        self._substrate_worker_active = True
        self._substrate_worker_thread = threading.current_thread().name
        try:
            if not self._collect_ambient:
                substrate = ServiceContainer.get("conscious_substrate", default=None)
                channels = frame.system.observed_channels()
                if substrate and hasattr(substrate, "inject_perceptual_frame") and channels:
                    substrate.inject_perceptual_frame(channels)
                    self._last_device_injection = frame.system.monotonic_ns
                    self._substrate_injections += 1
                return
            body = frame_to_runtime_body(frame)
            fusion = frame.fusion
            fusion_confidence = fusion.confidence if fusion is not None else 0.0
            fusion_uncertainty = fusion.uncertainty if fusion is not None else 1.0
            missing_modalities = (
                sorted(modality.value for modality in fusion.missing)
                if fusion is not None
                else [modality.value for modality in Modality]
            )
            unresolved_contradictions = (
                len(fusion.unresolved_contradictions) if fusion is not None else 0
            )

            # 1. Feed through PhenomenalEngine for affect computation
            engine = ServiceContainer.get("phenomenal_engine", default=None)
            if engine and hasattr(engine, "step"):
                from core.phenomenal_substrate.types import Event
                event = Event(
                    label=f"perceptual_frame_{frame.frame_id}",
                    source="perceptual_pump",
                    novelty=body.novelty,
                    threat=frame.threat_score(),
                    affiliation=body.social_contact,
                    control_gain=max(0.0, frame.user.presence - 0.5) * 0.3,
                    goal_delta=0.0,
                )
                experience = engine.step(body, event, recurrent_cycles=2)

                # 2. Inject the experience-derived affect into the substrate
                substrate = ServiceContainer.get("conscious_substrate", default=None)
                if substrate and hasattr(substrate, "inject_perceptual_frame"):
                    channels = frame.system.observed_channels() if (
                        fusion is None or fusion.has_usable(Modality.DEVICE)
                    ) else {}
                    if frame.user.available:
                        channels["user_presence"] = frame.user.presence
                    screen_novelty = frame.observed_screen_novelty
                    if screen_novelty is not None and (fusion is not None or frame.screen.available):
                        channels["screen_changed"] = float(screen_novelty > 0.0)
                    voice_activity = frame.observed_voice_activity
                    if frame.audio.available and voice_activity is not None:
                        channels["voice_activity"] = float(voice_activity)
                    substrate.inject_perceptual_frame({
                        **channels,
                        "source": "perceptual_pump",
                        "valence": experience.valence,
                        "arousal": experience.arousal,
                        "novelty": body.novelty,
                        "threat": frame.threat_score(),
                        "social": body.social_contact,
                        "active_app": frame.screen.active_app,
                        "timestamp": frame.timestamp,
                        "fusion_frame_id": fusion.frame_id if fusion is not None else "",
                        "perception_confidence": fusion_confidence,
                        "perception_uncertainty": fusion_uncertainty,
                        "missing_modalities": missing_modalities,
                        "unresolved_contradictions": unresolved_contradictions,
                    })
                    # Adapt projections so readouts track real affect
                    if hasattr(substrate, "adapt_projections"):
                        substrate.adapt_projections({
                            "valence": experience.valence,
                            "arousal": experience.arousal,
                            "curiosity": experience.curiosity,
                        }, lr=0.005)
                    self._substrate_injections += 1
                elif substrate and hasattr(substrate, "inject_observation"):
                    # Fallback to raw observation injection
                    substrate.inject_observation({
                        "source": "perceptual_pump",
                        "confidence": fusion_confidence,
                        "energy": body.audio_energy,
                        "summary": f"app={frame.screen.active_app} voice={frame.observed_voice_activity}",
                        "timestamp_unix": frame.timestamp,
                        "uncertainty": fusion_uncertainty,
                        "fusion_frame_id": fusion.frame_id if fusion is not None else "",
                    })
                    self._substrate_injections += 1

            else:
                # No phenomenal engine — inject directly into substrate
                substrate = ServiceContainer.get("conscious_substrate", default=None)
                if substrate and hasattr(substrate, "inject_observation"):
                    substrate.inject_observation({
                        "source": "perceptual_pump",
                        "confidence": fusion_confidence,
                        "energy": body.audio_energy,
                        "summary": f"screen={frame.screen.active_app} cpu={frame.system.cpu_percent:.0f}%",
                        "timestamp_unix": frame.timestamp,
                        "uncertainty": fusion_uncertainty,
                        "fusion_frame_id": fusion.frame_id if fusion is not None else "",
                    })
                    self._substrate_injections += 1

        except (ImportError, AttributeError, RuntimeError) as e:
            self._errors += 1
            record_degradation("perceptual_pump.substrate", e)
            if self._errors % 100 == 1:
                logger.debug("Substrate injection failed: %s", e)
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self._substrate_injection_last_ms = elapsed_ms
            self._substrate_injection_max_ms = max(
                self._substrate_injection_max_ms,
                elapsed_ms,
            )
            budget_ms = self.PUMP_DT * self.SUBSTRATE_INJECT_EVERY_N * 1000.0
            if elapsed_ms > budget_ms:
                self._substrate_injection_overruns += 1
                self._substrate_injection_overrun_streak += 1
                # A single overrun the next transaction recovers from is
                # backpressure: it costs this frame's freshness and nothing
                # else, because this runs off the pump thread. Warning on the
                # FIRST of every streak means an intermittently slow host
                # warns continuously — measured live 2026-09-07, repeatedly,
                # each one "(overruns=N, streak=1)".
                #
                # A run is different. That is a substrate not keeping up, and
                # the freshness gates downstream begin reading stale.
                persistent = (
                    self._substrate_injection_overrun_streak
                    >= self.SUBSTRATE_OVERRUNS_BEFORE_A_WARNING
                )
                if persistent or self._substrate_injection_overruns % 50 == 0:
                    logger.warning(
                        "Perceptual substrate transaction exceeded budget: %.1fms > %.1fms "
                        "(overruns=%d, streak=%d)",
                        elapsed_ms,
                        budget_ms,
                        self._substrate_injection_overruns,
                        self._substrate_injection_overrun_streak,
                    )
                elif self._substrate_injection_overrun_streak == 1:
                    logger.info(
                        "Perceptual substrate transaction exceeded budget once: "
                        "%.1fms > %.1fms (overruns=%d)",
                        elapsed_ms,
                        budget_ms,
                        self._substrate_injection_overruns,
                    )
            else:
                self._substrate_injection_overrun_streak = 0
            self._substrate_worker_active = False

    def request_device_confirmation(self, sampled_ns: int) -> bool:
        """Reacquire the device reading that just earned workspace attention."""
        if (not self.running or sampled_ns != self._regular_device_sample_ns or not sampled_ns
                or self._device_confirmation_pending or sampled_ns <= self._device_confirmation_attempted_ns):
            return False
        self._device_confirmation_pending = sampled_ns
        return True

    def _observe_device_field(self, sample: SystemState) -> None:
        runtime = ServiceContainer.peek("being_runtime", default=None)
        max_age_s = self._synchronizer.policy.max_age_s.get(Modality.DEVICE)
        if runtime is None or max_age_s is None:
            return
        runtime.field.observe_device(
            source=sample.source,
            sampled_ns=sample.monotonic_ns,
            observed_at=sample.timestamp,
            max_age_s=max_age_s,
            channels=sample.normalized_channels(),
        )

    def _observe_device_dynamics(self, sample: SystemState) -> None:
        try:
            model = ServiceContainer.get("unified_world_model", default=None)
            if model is None:
                return
            model.observe_device(sample.monotonic_ns, sample.source, sample.normalized_channels())
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("perceptual_pump.device_dynamics", exc, enforce_failure_policy=False)

    def _update_world_state(self, frame: PerceptualFrame) -> None:
        """Push perceptual data into WorldState for downstream consumers."""
        try:
            ws = ServiceContainer.get("world_state", default=None)
            if not ws:
                return
            fusion = frame.fusion

            def supported(modality: Modality, key: str, acquisition: str) -> bool:
                return fusion is None or fusion.supports_acquisition(modality, key, acquisition)

            screen_acquisition = frame.screen.acquisition_id
            audio_acquisition = frame.audio.capture_id
            vision_available = self._collect_ambient or frame.screen.available
            app_current = vision_available and supported(Modality.VISION, "screen.active_app", screen_acquisition)
            title_current = vision_available and supported(Modality.VISION, "screen.window_title", screen_acquisition)
            audio_available = self._collect_ambient or frame.audio.available
            voice_activity = frame.observed_voice_activity if audio_available else None
            speech_current = audio_available and supported(Modality.SPEECH, "speech.transcript_digest", audio_acquisition)
            system_acquisition = f"perceptual_pump.system:{frame.system.monotonic_ns}"

            hash_current = bool(frame.screen.content_hash) and supported(
                Modality.TEXT, "screen.text_digest", frame.screen.text_acquisition_id,
            )
            # Scalar consumers also need retractions when corroboration expires.
            for attribute, value, current in (
                ("active_foreground_app", frame.screen.active_app, app_current),
                ("active_window_title", frame.screen.window_title, title_current),
                ("screen_content_hash", frame.screen.content_hash, hash_current),
            ):
                if current and hasattr(ws, attribute):
                    setattr(ws, attribute, value)
                    self._published_screen_fields[attribute] = value
                elif fusion is not None and attribute in self._published_screen_fields:
                    previous = self._published_screen_fields.pop(attribute)
                    if getattr(ws, attribute, None) == previous:
                        setattr(ws, attribute, "")
            audio_energy = frame.observed_audio_energy if audio_available else None
            if audio_energy is not None and hasattr(ws, "ambient_audio_level"):
                ws.ambient_audio_level = audio_energy
            latest_voice_at = float(getattr(ws, "last_voice_activity_at", 0.0))
            if hasattr(ws, "voice_activity_detected"):
                if voice_activity is not None and frame.audio.timestamp >= latest_voice_at:
                    ws.voice_activity_detected = voice_activity
                    if voice_activity and hasattr(ws, "last_voice_activity_at"):
                        ws.last_voice_activity_at = frame.audio.timestamp
                        self._published_voice_activity_at = frame.audio.timestamp
                elif (voice_activity is None and self._published_voice_activity_at
                      and latest_voice_at == self._published_voice_activity_at):
                    ws.voice_activity_detected = False
                    self._published_voice_activity_at = 0.0
            transcript = frame.audio.transcript_full or frame.audio.transcript_snippet
            transcript_changed = bool(
                transcript
                and transcript != str(getattr(ws, "last_voice_transcript", "") or "")
            )
            new_transcript = (speech_current and hasattr(ws, "last_voice_transcript") and transcript
                              and frame.audio.timestamp > float(getattr(ws, "last_voice_transcript_at", 0.0)))
            if new_transcript:
                # Full fidelity here: the wake-word command lane reads this
                # field, and the 200-char display snippet used to truncate
                # long spoken commands mid-utterance.
                ws.last_voice_transcript = transcript
                if hasattr(ws, "last_voice_transcript_at"):
                    ws.last_voice_transcript_at = frame.audio.timestamp or frame.timestamp
                if hasattr(ws, "last_audio_source_assessment"):
                    ws.last_audio_source_assessment = {
                        "source": "perceptual_pump_audio",
                        "response_authorized": False,
                        "attention_mode": "listen",
                        "transcript_changed": transcript_changed,
                        "fusion_frame_id": fusion.frame_id if fusion is not None else "legacy",
                        "confidence": fusion.confidence if fusion is not None else frame.audio.confidence,
                        "provenance": ["audio_transcript"],
                        "visual_speech_evidence": False,
                    }

            if frame.system.available:
                if frame.system.cpu_observed and supported(Modality.DEVICE, "device.cpu_percent", system_acquisition):
                    ws.cpu_percent = frame.system.cpu_percent
                if frame.system.memory_observed and supported(Modality.DEVICE, "device.memory_percent", system_acquisition):
                    ws.memory_percent = frame.system.memory_percent
                if frame.system.thermal_observed and supported(Modality.BODY, "body.thermal_pressure", system_acquisition):
                    ws.thermal_pressure = frame.system.thermal_pressure
                if frame.system.battery_observed and supported(Modality.DEVICE, "device.battery_percent", system_acquisition):
                    ws.battery_percent = frame.system.battery_percent
                if frame.system.battery_observed and supported(Modality.DEVICE, "device.battery_charging", system_acquisition):
                    ws.battery_charging = frame.system.battery_charging

            if fusion is not None and hasattr(ws, "set_belief"):
                ws.set_belief(
                    "perception.fusion_confidence",
                    fusion.confidence,
                    confidence=1.0,
                    source="multimodal_synchronizer",
                    ttl=30.0,
                )
                ws.set_belief(
                    "perception.uncertainty",
                    fusion.uncertainty,
                    confidence=1.0,
                    source="multimodal_synchronizer",
                    ttl=30.0,
                )
                ws.set_belief(
                    "perception.missing_modalities",
                    {
                        modality.value: reason.value
                        for modality, reason in sorted(
                            fusion.missing.items(), key=lambda item: item[0].value
                        )
                    },
                    confidence=1.0,
                    source="multimodal_synchronizer",
                    ttl=30.0,
                )
                ws.set_belief(
                    "perception.unresolved_contradictions",
                    [item.key for item in fusion.unresolved_contradictions],
                    confidence=1.0,
                    source="multimodal_synchronizer",
                    ttl=30.0,
                )
                published = set()
                for belief_key in fusion.directives.memory_candidates:
                    belief = fusion.belief(belief_key)
                    if belief is None or belief.value is None:
                        continue
                    ws.set_belief(
                        f"perception.{belief.key}",
                        belief.value,
                        confidence=belief.confidence,
                        source="multimodal_synchronizer",
                        ttl=30.0,
                    )
                    published.add(belief.key)
                if hasattr(ws, "withdraw_belief"):
                    for key in self._published_fused_beliefs - published:
                        ws.withdraw_belief(f"perception.{key}", source="multimodal_synchronizer")
                self._published_fused_beliefs = published

            # Generate salient events for significant changes
            vision_event = fusion.observations.get(Modality.VISION) if fusion is not None else None
            vision_event_id = vision_event.event_id if vision_event is not None else "legacy"
            app_switched = frame.screen.screen_changed if fusion is None else frame._claim(
                Modality.VISION, "screen.app_changed", screen_acquisition,
            ) is True
            if (
                app_current
                and app_switched
                and frame.screen.active_app
                and self._last_world_event_ids.get(Modality.VISION) != vision_event_id
            ):
                ws.record_event(
                    f"App switched to {frame.screen.active_app}",
                    source="perception",
                    salience=0.4,
                    ttl=120,
                    fusion_frame_id=fusion.frame_id if fusion is not None else "legacy",
                    evidence_event_id=vision_event_id,
                )
                self._last_world_event_ids[Modality.VISION] = vision_event_id

            if new_transcript and voice_activity and transcript_changed:
                ws.record_event(
                    f"Voice detected: {frame.audio.transcript_snippet[:80]}",
                    source="perception",
                    salience=0.7,
                    ttl=60,
                    fusion_frame_id=fusion.frame_id if fusion is not None else "legacy",
                    visual_speech_evidence=False,
                )

        except (ImportError, AttributeError, RuntimeError) as e:
            record_degradation("perceptual_pump.world_state", e)


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_pump_instance: PerceptualPump | None = None


def get_perceptual_pump() -> PerceptualPump:
    """Get or create the global PerceptualPump."""
    global _pump_instance
    registered = ServiceContainer.get("perceptual_pump", default=None)
    if isinstance(registered, PerceptualPump):
        return registered
    if _pump_instance is None:
        _pump_instance = PerceptualPump()
    return _pump_instance


__all__ = [
    "PerceptualPump",
    "PerceptualFrame",
    "ScreenState",
    "AudioState",
    "SystemState",
    "UserState",
    "frame_to_runtime_body",
    "get_perceptual_pump",
]
