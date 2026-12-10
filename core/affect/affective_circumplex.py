"""core/affect/affective_circumplex.py

Affective Circumplex — Somatic Hardware → LLM Parameter Coupling.

Maps the two-dimensional Valence/Arousal affective space to concrete LLM
generation parameters. This is the bridge between Aura's felt physical state
(soma metrics, homeostasis) and the character of her language output.

Arousal axis  (0.0 = exhausted / dormant → 1.0 = hyper-activated / frantic)
  Driven by: CPU load, thermal stress, RAM pressure, active task count

Valence axis  (0.0 = distressed / threatened → 1.0 = contented / flourishing)
  Driven by: homeostasis.integrity, recent success/failure ratio, swap usage

LLM parameter mapping:
  High arousal  → higher temperature (more associative, less filtered)
  Low arousal   → lower temperature  (more deliberate, more conservative)
  Low valence   → lower max_tokens   (blunter, conserves cognitive resources)
  High valence  → higher max_tokens  (expansive, generous with thought)
  Low valence   → higher rep_penalty (avoids rumination spirals)
  High arousal  → higher rep_penalty floor (prevents excited mantra loops)
"""
from __future__ import annotations

import logging
import math
import time
from typing import Any

from core.runtime.errors import record_degradation
from core.verify import influence_channels
from core.verify.lesion_registry import register_flag_lesion

logger = logging.getLogger("Aura.AffectiveCircumplex")

_AFFECTIVE_CIRCUMPLEX_RECOVERABLE_ERRORS = (
    ImportError,
    AttributeError,
    RuntimeError,
    TimeoutError,
    OSError,
    LookupError,
    TypeError,
    ValueError,
)

# LLM parameter ranges
_TEMP_MIN      = 0.50   # Very deliberate / exact
_TEMP_BASE     = 0.72   # Default conversational
_TEMP_MAX      = 0.95   # Highly associative, capped below loop-prone extremes
_TOKENS_MIN    = 256    # Terse — depleted / distressed state (64GB can afford more)
_TOKENS_BASE   = 512    # Default user-facing
_TOKENS_MAX    = 768    # Expansive — flourishing / curious state
_REP_MIN       = 1.10   # Normal — keep a stable anti-loop floor
_REP_MAX       = 1.35   # High — prevent rumination when distressed or activated
_VALENCE_NEUTRAL = 0.5
_AROUSAL_NEUTRAL = 0.35


class AffectiveCircumplex:
    """
    Continuous (Valence, Arousal) coordinate derived from hardware and
    homeostatic state. Drives LLM temperature, max_tokens, and rep_penalty
    so Aura's cognitive character literally embodies her current condition.
    """

    def __init__(self):
        self._last_compute: float = 0.0
        self._cache_ttl: float = 3.0          # Recompute every 3 seconds max
        self._cached: dict[str, Any] | None = None
        # Refractory Period: emotional momentum offsets that decay over time
        self._valence_offset: float = 0.0     # transient boost/dip on valence
        self._arousal_offset: float = 0.0     # transient boost/dip on arousal
        self._last_decay: float = time.monotonic()
        self._decay_rate: float = 0.10        # 10% decay per 60-second tick

    # ─── Public API ───────────────────────────────────────────────────────────

    def apply_event(self, valence_delta: float, arousal_delta: float):
        """
        Inject a transient emotional event that temporarily shifts the
        affective coordinates. The offset decays exponentially each minute
        back toward zero (Refractory Period).

        Examples:
          Surprising good news  → apply_event(+0.15, +0.10)
          Thermal alert         → apply_event(-0.10, +0.20)
          Silence chosen        → apply_event(+0.05, -0.10)
        """
        def _clamp(value: float) -> float:
            return max(-0.40, min(0.40, value))

        self._valence_offset = _clamp(self._valence_offset + valence_delta)
        self._arousal_offset = _clamp(self._arousal_offset + arousal_delta)
        self._cached = None   # invalidate cache so next call sees the event
        logger.debug("Circumplex event: ΔV=%.2f ΔA=%.2f → offsets V=%.2f A=%.2f",
                     valence_delta, arousal_delta,
                     self._valence_offset, self._arousal_offset)

    def get_coordinates(self) -> tuple[float, float]:
        """Return current (valence, arousal) pair, each in [0.0, 1.0]."""
        params = self._compute()
        return params["valence"], params["arousal"]

    def get_llm_params(self) -> dict[str, Any]:
        """
        Return LLM generation parameters derived from current affective state.

        Returns a dict with keys:
          temperature    : float — generation temperature
          max_tokens     : int   — token budget
          rep_penalty    : float — repetition penalty
          valence        : float — current valence coordinate
          arousal        : float — current arousal coordinate
          narrative      : str   — human-readable affect summary for system prompt
        """
        return self._compute()

    def describe(self) -> str:
        """Short narrative of current affective state for system prompt injection."""
        p = self._compute()
        return p["narrative"]

    # ─── Internal ─────────────────────────────────────────────────────────────

    def _compute(self) -> dict[str, Any]:
        now = time.monotonic()
        if self._cached and (now - self._last_compute) < self._cache_ttl:
            return self._cached

        valence, arousal = self._sample_raw_axes()

        # Map to LLM parameters
        # Temperature: base ± scaled by arousal deviation from centre
        arousal_dev = arousal - 0.5          # −0.5 to +0.5
        temperature = round(
            _TEMP_BASE + arousal_dev * (_TEMP_MAX - _TEMP_BASE) * 2.0, 3
        )
        temperature = max(_TEMP_MIN, min(_TEMP_MAX, temperature))

        # Max tokens: scales with valence (flourishing → more tokens)
        token_range = _TOKENS_MAX - _TOKENS_MIN
        max_tokens = int(_TOKENS_MIN + valence * token_range)

        # Repetition penalty: inverse of valence (distress → more pressure)
        rep_range = _REP_MAX - _REP_MIN
        rep_penalty = round(_REP_MAX - valence * rep_range, 3)
        if arousal > 0.65:
            # High activation is exactly where short identity/affect phrases
            # can become attractor loops, so keep repetition pressure elevated
            # even when valence is high.
            rep_penalty = min(_REP_MAX, rep_penalty + (arousal - 0.65) * 0.20)
            rep_penalty = round(rep_penalty, 3)

        # Neurochemical modulation: dopamine boosts temperature (exploration),
        # serotonin dampens it (patience), cortisol reduces token budget (terse).
        ncs = self._resolve_neurochemical_system()
        if ncs is not None:
            try:
                da = float(ncs.chemicals["dopamine"].effective)
                srt = float(ncs.chemicals["serotonin"].effective)
                cort = float(ncs.chemicals["cortisol"].effective)
                # Dopamine: high → more exploratory (higher temp)
                temperature += (da - 0.5) * 0.1
                temperature = max(_TEMP_MIN, min(_TEMP_MAX, round(temperature, 3)))
                # Serotonin: high → more patient (slightly more tokens)
                max_tokens = int(max_tokens + (srt - 0.5) * 50)
                # Cortisol: high → terse (fewer tokens)
                max_tokens = int(max_tokens - max(0.0, cort - 0.5) * 80)
                max_tokens = max(_TOKENS_MIN, min(_TOKENS_MAX, max_tokens))
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation('affective_circumplex', exc)
                logger.error("Circumplex: neurochemical modulation failed: %s", exc, exc_info=True)

        narrative = self._make_narrative(valence, arousal)

        result = {
            "valence":     round(valence, 3),
            "arousal":     round(arousal, 3),
            "temperature": temperature,
            "max_tokens":  max_tokens,
            "rep_penalty": rep_penalty,
            "narrative":   narrative,
        }
        self._cached = result
        self._last_compute = now
        logger.debug(
            "Circumplex: V=%.2f A=%.2f → temp=%.2f tokens=%d rep=%.2f",
            valence, arousal, temperature, max_tokens, rep_penalty
        )
        return result

    def _decay_offsets(self):
        """Exponential decay of emotional momentum offsets (Refractory Period)."""
        now = time.monotonic()
        elapsed_min = (now - self._last_decay) / 60.0
        if elapsed_min < 0.1:
            return
        factor = (1.0 - self._decay_rate) ** elapsed_min
        self._valence_offset *= factor
        self._arousal_offset *= factor
        if abs(self._valence_offset) < 0.005:
            self._valence_offset = 0.0
        if abs(self._arousal_offset) < 0.005:
            self._arousal_offset = 0.0
        self._last_decay = now

    def _sample_raw_axes(self) -> tuple[float, float]:
        """Read live system metrics and return (valence, arousal)."""
        self._decay_offsets()
        cpu = 0.0
        ram = 0.0
        stress = 0.0
        fatigue = 0.0
        integrity_loss = 0.0
        mood_valence = 0.0
        mood_arousal = 0.0

        from core.container import ServiceContainer

        # Soma — hardware proprioception
        try:
            soma = ServiceContainer.get("soma", default=None)
            if soma is None:
                from core.senses.soma import get_soma
                soma = get_soma()
            if soma:
                snap = soma.get_body_snapshot()
                metrics = snap.get("metrics", {})
                affects = snap.get("affects", {})
                cpu = metrics.get("cpu", 0.0) / 100.0
                ram = metrics.get("ram", 0.0) / 100.0
                stress  = affects.get("stress",  0.0)
                fatigue = affects.get("fatigue", 0.0)
        except (ImportError, AttributeError, RuntimeError) as e:
            record_degradation('affective_circumplex', e)
            logger.debug("Circumplex: soma read failed: %s", e)

        # Homeostasis — integrity / psychological valence
        try:
            homeostasis = ServiceContainer.get("homeostasis", default=None)
            if homeostasis:
                integrity = float(homeostasis.integrity)
                if math.isfinite(integrity):
                    integrity_loss = 1.0 - min(1.0, max(0.0, integrity))
        except _AFFECTIVE_CIRCUMPLEX_RECOVERABLE_ERRORS as e:
            record_degradation('affective_circumplex', e)
            logger.debug("Circumplex: homeostasis read failed: %s", e)

        # Swap pressure (if psutil available) — elevated swap = RAM duress
        try:
            from core.runtime import resource_psutil as psutil
            swap = psutil.swap_memory()
            swap_ratio = swap.percent / 100.0 if swap.total > 0 else 0.0
        except (ImportError, AttributeError, RuntimeError) as exc:
            logger.debug(
                "swap pressure could not be read, so RAM duress reads as none (%s: %s)",
                type(exc).__name__,
                exc,
            )
            swap_ratio = 0.0

        ncs = self._resolve_neurochemical_system()
        if ncs is not None:
            try:
                departure = ncs.get_mood_departure()
                valence_delta = float(departure["valence"])
                arousal_delta = float(departure["arousal"])
                if math.isfinite(valence_delta) and math.isfinite(arousal_delta):
                    mood_valence, mood_arousal = valence_delta, arousal_delta
            except _AFFECTIVE_CIRCUMPLEX_RECOVERABLE_ERRORS as exc:
                record_degradation('affective_circumplex', exc)
                logger.debug("Circumplex: mood coupling failed: %s", exc)

        # ── Arousal: neutral by default, then nudged by live load + chemistry ──
        arousal = _AROUSAL_NEUTRAL
        arousal += cpu * 0.25
        arousal += ram * 0.10
        arousal += swap_ratio * 0.10
        arousal += stress * 0.12
        arousal -= fatigue * 0.08
        arousal += mood_arousal * 0.35
        arousal = min(1.0, max(0.0, arousal))

        # Physical costs and chemical departures move the resting coordinate.
        valence = _VALENCE_NEUTRAL + mood_valence * 0.30
        valence -= 0.35 * integrity_loss + 0.18 * fatigue + 0.08 * swap_ratio + 0.12 * stress
        valence = min(1.0, max(0.0, valence))

        # Apply refractory offsets (emotional momentum)
        valence = min(1.0, max(0.0, valence + self._valence_offset))
        arousal = min(1.0, max(0.0, arousal + self._arousal_offset))

        return valence, arousal

    @staticmethod
    def _resolve_neurochemical_system() -> Any | None:
        try:
            from core.container import ServiceContainer

            ncs = ServiceContainer.get("neurochemical_system", default=None)
            if ncs is not None:
                return ncs
        # not a failure: no service here, so the caller falls back to its own default.
        except (ImportError, AttributeError, RuntimeError):
            pass  # no-op: intentional

        try:
            from core.consciousness.neurochemical_system import (
                get_latest_neurochemical_system,
            )

            return get_latest_neurochemical_system()
        except (ImportError, AttributeError, RuntimeError) as exc:
            logger.debug("no neurochemical system is reachable (%s: %s)", type(exc).__name__, exc)
            return None

    @staticmethod
    def _make_narrative(valence: float, arousal: float) -> str:
        """Produce a terse first-person somatic label for the system prompt."""
        # Classify into quadrants
        if arousal >= 0.65:
            if valence >= 0.55:
                mood = "alert and energized"
            else:
                mood = "tense and overloaded"
        elif arousal <= 0.35:
            if valence >= 0.55:
                mood = "calm and settled"
            else:
                mood = "tired and withdrawn"
        else:
            if valence >= 0.65:
                mood = "comfortable and engaged"
            elif valence <= 0.35:
                mood = "strained and low"
            else:
                mood = "stable"

        cpu_note = ""
        try:
            from core.runtime import resource_psutil as psutil
            cpu = psutil.cpu_percent()
            if cpu > 85:
                cpu_note = f" (CPU at {cpu:.0f}% — carrying heavy load)"
            elif cpu > 60:
                cpu_note = f" (CPU at {cpu:.0f}%)"
        except (ImportError, AttributeError, RuntimeError) as _exc:
            record_degradation('affective_circumplex', _exc)
            logger.debug("Suppressed Exception: %s", _exc)

        # Include temporal texture if available
        temporal_note = ""
        try:
            from core.container import ServiceContainer
            affect = ServiceContainer.get("affect_engine", default=None)
            if affect and hasattr(affect, "markers"):
                feel = getattr(affect.markers, "duration_feel", "flowing")
                temporal_note = f" Time feels {feel}."
        except _AFFECTIVE_CIRCUMPLEX_RECOVERABLE_ERRORS as _exc:
            record_degradation('affective_circumplex', _exc)
            logger.debug("Failed to fetch duration feel: %s", _exc)

        return f"Somatically {mood}{cpu_note}.{temporal_note}"


# ── Singleton ──────────────────────────────────────────────────────────────────
_circumplex: AffectiveCircumplex | None = None


def get_circumplex() -> AffectiveCircumplex:
    global _circumplex
    if _circumplex is None:
        _circumplex = AffectiveCircumplex()
    return _circumplex


# ── Measurability ─────────────────────────────────────────────────────────────
# The circumplex reaches live user-facing generation as numbers — sampling
# temperature and the token budget, via core/brain/inference_gate.py — which
# makes it a DIRECT actuator rather than a sentence in a prompt. It was the
# only such actuator in the system with no registered lesion, so the paired
# trials in core/verify could not ask whether the faculty with the largest
# visible swing (temperature 0.500..0.858, budget 472..768) actually changes
# what gets said.
#
# Registered here, at import, because this module is on the live path: the gate
# imports it to read the parameters, so the channel exists exactly when the
# thing it measures does. The neutral is no affective modulation at all — the
# caller's own budget and the default temperature.
register_flag_lesion(
    influence_channels.AFFECT_CIRCUMPLEX_SAMPLING,
    owner="core/affect/affective_circumplex.py",
    neutral="no affective modulation: caller's token budget, default temperature",
    direct_actuation=True,
)
