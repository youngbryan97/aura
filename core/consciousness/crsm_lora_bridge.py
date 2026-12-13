"""Observe how CRSM and affect change across inference.

These measurements feed experience consolidation. The verified training path
uses evidence about the result of a task; felt change cannot establish it.
"""
from __future__ import annotations

import json
import logging
import os
import math
import time
from collections import deque
from dataclasses import dataclass, replace

from core.runtime.component_health import ComponentHealth
from core.runtime.errors import record_degradation
from core.runtime.lockdep import checked_lock
from core.runtime.state_ownership import state_root

logger = logging.getLogger("Aura.CRSMLoraBridge")

MAX_BUFFER_SIZE     = 500    # rolling capture buffer
PERSIST_PATH        = state_root() / "data" / "crsm_lora_buffer.jsonl"

TRAINING_RETENTION_DAYS = 30
FLUSH_EVERY = 20


def _capture_enabled() -> bool:
    return str(os.environ.get("AURA_SUBSTRATE_TRAINING_CAPTURE", "on")).strip().lower() not in {
        "0", "false", "no", "off",
    }


def _retention_window_s() -> float:
    """Retention window in seconds, from policy or its environment override."""
    raw = os.environ.get("AURA_TRAINING_RETENTION_DAYS", "")
    try:
        days = float(raw) if str(raw).strip() else float(TRAINING_RETENTION_DAYS)
    except (TypeError, ValueError):
        days = float(TRAINING_RETENTION_DAYS)
    if not math.isfinite(days) or days <= 0:
        # A non-positive window would mean "keep nothing", which is far more
        # likely a typo than an intention. Fall back to the stated policy.
        days = float(TRAINING_RETENTION_DAYS)
    return days * 86_400.0


@dataclass(frozen=True, slots=True)
class CapturedMoment:
    timestamp: float
    surprise_magnitude: float
    hedonic_before: float
    hedonic_after: float
    crsm_hidden_norm: float


class CRSMLoraBridge:
    """Pair before and after measurements for the same inference turn."""

    def __init__(self):
        self._lock = checked_lock("crsm_lora_bridge.observations", reentrant=True)
        self._buffer: deque[CapturedMoment] = deque(maxlen=MAX_BUFFER_SIZE)
        self._pending: dict[str, CapturedMoment] = {}
        self._capture_count = 0
        self._flush_count = 0
        self._completed_flushes = 0
        self._flush_active = False
        self._flush_again = False
        self._last_flush_failure: ComponentHealth | None = None
        self._capture_health = ComponentHealth(None, "No inference turn has yielded both observations")
        self._expired_by_retention = 0
        self._status_cache: tuple[float, dict] | None = None

    def pre_inference_capture(
        self,
        *,
        turn_id: str,
        surprise_magnitude: float,
        hedonic_score: float,
        crsm_hidden_norm: float,
    ) -> None:
        if not turn_id or not _capture_enabled():
            return
        if not all(math.isfinite(number) for number in (surprise_magnitude, hedonic_score, crsm_hidden_norm)):
            with self._lock:
                self._capture_health = ComponentHealth(0.0, "A before-inference observation was nonfinite").at_sample()
            return
        moment = CapturedMoment(time.time(), surprise_magnitude, hedonic_score, hedonic_score, crsm_hidden_norm)
        with self._lock:
            self._pending.setdefault(turn_id, moment)
            while len(self._pending) > MAX_BUFFER_SIZE:
                self._pending.pop(next(iter(self._pending)))

    def post_inference_capture(self, *, turn_id: str, hedonic_after: float | None) -> None:
        with self._lock:
            moment = self._pending.pop(turn_id, None)
            if moment is None:
                return
            if hedonic_after is None:
                self._capture_health = ComponentHealth(None, "The after-inference affect reading was unavailable")
                self._status_cache = None
                return
            if not math.isfinite(hedonic_after):
                self._capture_health = ComponentHealth(0.0, "An after-inference observation was nonfinite").at_sample()
                return
            self._buffer.append(replace(moment, hedonic_after=hedonic_after))
            self._capture_count += 1
            self._capture_health = ComponentHealth(1.0, "The inference turn supplied both finite observations").at_sample()
            self._status_cache = None
            should_flush = self._capture_count % FLUSH_EVERY == 0
        if should_flush:
            self._persist_buffer()

    def recent_observations(self) -> tuple[CapturedMoment, ...]:
        with self._lock:
            return tuple(self._buffer)

    def flush_all(self) -> None:
        with self._lock:
            has_observations = bool(self._buffer)
        if has_observations:
            self._persist_buffer()

    def observe_health(self) -> ComponentHealth:
        """Report the bridge's paired observations and its own write failures."""
        if not _capture_enabled():
            return ComponentHealth(None, "Inference observation capture is disabled")
        with self._lock:
            return self._last_flush_failure or self._capture_health

    def _status_cache_ttl_s(self) -> float:
        default = 0.0 if os.environ.get("PYTEST_CURRENT_TEST") else 5.0
        try:
            return max(0.0, float(os.getenv("AURA_CRSM_STATUS_CACHE_TTL_S", str(default))))
        except (TypeError, ValueError):
            return default

    def get_status(self, *, force_refresh: bool = False) -> dict:
        ttl = self._status_cache_ttl_s()
        now = time.monotonic()
        if not force_refresh and ttl > 0.0 and self._status_cache is not None:
            cached_at, cached = self._status_cache
            if now - cached_at <= ttl:
                status = dict(cached)
                status["_cached"] = True
                status["_cache_age_s"] = round(now - cached_at, 3)
                return status

        with self._lock:
            status = {
                "buffer_size": len(self._buffer),
                "capture_count": self._capture_count,
                "observation_flushes_queued": self._flush_count,
                "observation_snapshots_written": self._completed_flushes,
                "observation_snapshot_pending": self._flush_active,
                "expired_by_retention": self._expired_by_retention,
                "retention_days": TRAINING_RETENTION_DAYS,
                "observation_capture_enabled": _capture_enabled(),
            }
        # Loop-closure verification can hash and parse the training corpus. Normal
        # status readers consume the prewarmed integrity snapshot so inference and
        # HTTP callers never perform that work inline. Training/diagnostic callers
        # retain an explicit force-refresh path for current transaction proof.
        try:
            if force_refresh:
                from core.consciousness.crsm_loop_monitor import get_crsm_loop_monitor

                status["loop"] = get_crsm_loop_monitor().loop_state()
                status["loop_read_model"] = {"serving": "forced_current"}
            else:
                from core.runtime.integrity_audit import read_integrity_audit

                integrity = read_integrity_audit()
                status["loop"] = integrity.get("crsm_loop") or None
                status["loop_read_model"] = dict(
                    integrity.get("integrity_read_model") or {}
                )
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
            status["loop"] = None
            status["loop_read_model"] = {"serving": "unavailable"}
        if ttl > 0.0:
            self._status_cache = (now, dict(status))
        return status

    def _expire_stale_moments(self) -> None:
        """Drop captured moments past the retention window.

        Runs at persist time so the file on disk never carries a moment
        older than the policy allows, and so the expiry is observable in the
        same place the corpus is written.
        """
        cutoff = time.time() - _retention_window_s()
        live = [m for m in self._buffer if float(m.timestamp or 0.0) >= cutoff]
        expired = len(self._buffer) - len(live)
        if not expired:
            return
        self._buffer.clear()
        self._buffer.extend(live)
        self._expired_by_retention += expired
        logger.info(
            "CRSMLoraBridge: expired %d captured moment(s) past the %s-day "
            "retention window (%d expired since boot).",
            expired,
            TRAINING_RETENTION_DAYS,
            self._expired_by_retention,
        )

    def _persist_buffer(self) -> None:
        """Request a serial snapshot without holding the observations lock."""
        from core.runtime.executors import behind_the_loop

        with self._lock:
            self._flush_count += 1
            self._status_cache = None
            if self._flush_active:
                self._flush_again = True
                return
            self._flush_active = True
        try:
            behind_the_loop(f"crsm_lora_bridge.snapshot:{id(self)}", self._write_observation_snapshots)
        except (OSError, RuntimeError, ValueError) as exc:
            with self._lock:
                self._flush_active = self._flush_again = False
                self._last_flush_failure = ComponentHealth(0.0, "The observation writer could not run").at_sample()
                self._status_cache = None
            record_degradation("crsm_lora_bridge", exc, action="retained the observation snapshot in memory")

    def _write_observation_snapshots(self) -> None:
        from core.governance_context import local_internal_governed_scope
        from core.runtime.file_write_gateway import get_file_write_gateway

        while True:
            with self._lock:
                self._flush_again = False
                self._expire_stale_moments()
                recent = tuple(self._buffer)[-100:]
            failure = None
            try:
                lines = [json.dumps({
                    "timestamp": moment.timestamp,
                    "surprise": moment.surprise_magnitude,
                    "hedonic_before": moment.hedonic_before,
                    "hedonic_after": moment.hedonic_after,
                    "crsm_hidden_norm": moment.crsm_hidden_norm,
                }) for moment in recent]
                with local_internal_governed_scope("crsm_lora_bridge.persist_buffer", domain="file_write"):
                    get_file_write_gateway().write_text(
                        PERSIST_PATH, "\n".join(lines) + ("\n" if lines else ""), source="crsm_lora_bridge.persist_buffer",
                    )
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                failure = ComponentHealth(0.0, "The observation snapshot could not be written").at_sample()
                record_degradation("crsm_lora_bridge", exc, action="retained the observation snapshot in memory")
            with self._lock:
                self._last_flush_failure = failure
                if failure is None:
                    self._completed_flushes += 1
                self._status_cache = None
                if not self._flush_again:
                    self._flush_active = False
                    return


# ── Singleton ──────────────────────────────────────────────────────────────────

_bridge: CRSMLoraBridge | None = None


def get_crsm_lora_bridge() -> CRSMLoraBridge:
    global _bridge
    if _bridge is None:
        _bridge = CRSMLoraBridge()
    return _bridge
