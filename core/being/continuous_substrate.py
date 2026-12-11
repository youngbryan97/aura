from __future__ import annotations

import hashlib
import math
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DeviceFieldInput:
    source: str
    sampled_ns: int
    observed_at: float
    expires_at: float
    channels: tuple[tuple[str, float], ...]

    @property
    def limiting_pressure(self) -> float:
        return max(value for _, value in self.channels)


@dataclass(frozen=True)
class ContinuousFieldPacket:
    tick: int
    timestamp: float
    monotonic_time: float
    state: tuple[float, ...]
    elapsed_s: float
    private_residue_hash: str
    device_input: DeviceFieldInput | None = None


class ContinuousSelfField:
    """Small continuous-time self/world field.

    The field is intentionally dependency-light. It gives Aura a persistent
    temporal substrate that keeps evolving between foreground turns and can be
    sampled by Cortex, Will, tests, and proof artifacts.
    """

    def __init__(self, *, dim: int = 32) -> None:
        self.dim = max(8, int(dim))
        self._state = [0.0 for _ in range(self.dim)]
        self._lock = threading.RLock()
        #: Where elapsed time is read. The monotonic clock by default: it does
        #: not advance while the machine sleeps, so one step after a wake is
        #: not an Euler step over hours. See `use_clock`.
        self._clock = time.monotonic
        self._last_step = self._clock()
        self._created = self._last_step
        self._tick = 0
        self._last_device_ns = 0
        self._device_input: DeviceFieldInput | None = None
        self._thread: threading.Thread | None = None
        self._running = False

    def use_clock(self, clock: Any) -> None:
        """Read elapsed time from `clock` from now on, keeping the field's age.

        The subject-core harness gives the organism a clock of its own that
        advances by a fixed step per frame and rewinds on a restore. Every
        other integrator in her reads it through `time.time`; this one read the
        machine's monotonic clock, so two arms from one snapshot stepped it
        over whatever time each happened to take.
        """
        with self._lock:
            age = self._clock() - self._created
            now = clock()
            self._clock = clock
            self._last_step = now
            self._created = now - age
            self._device_input = None
            self._last_device_ns = 0

    def start(self, *, hz: float = 20.0) -> None:
        if self._running:
            return
        interval = 1.0 / max(1.0, min(100.0, float(hz)))
        self._running = True

        def _loop() -> None:
            while self._running:
                self.step()
                time.sleep(interval)

        self._thread = threading.Thread(target=_loop, name="AuraNowContinuousSelfField", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def observe_device(
        self,
        *,
        source: str,
        sampled_ns: int,
        observed_at: float,
        max_age_s: float,
        channels: Mapping[str, float],
    ) -> bool:
        """Hold one ordered acquisition for its remaining valid lifetime."""
        with self._lock:
            now = self._clock()
            acquired_ago = (time.monotonic_ns() - sampled_ns) / 1_000_000_000
            remaining = max_age_s - acquired_ago
            if (sampled_ns <= self._last_device_ns or acquired_ago < 0
                    or not math.isfinite(remaining) or remaining <= 0.0
                    or not math.isfinite(observed_at) or observed_at <= 0.0):
                return False
            if now > self._last_step:
                self.step()
            self._last_device_ns = sampled_ns
            values = tuple(sorted(
                (name, value) for name, value in channels.items()
                if math.isfinite(value) and 0.0 <= value <= 1.0
            ))
            self._device_input = DeviceFieldInput(source, sampled_ns, observed_at, now + remaining, values) if values else None
            return bool(values)

    def step(
        self,
        telemetry: dict[str, float] | None = None,
        cognitive_projection: tuple[float, ...] | None = None,
        *,
        dt: float | None = None,
    ) -> ContinuousFieldPacket:
        with self._lock:
            now = self._clock()
            elapsed = max(0.001, float(dt) if dt is not None else now - self._last_step)
            sample = self._device_input
            # A step spanning expiry receives only the valid part of the
            # held input. Foreground samples already supply body pressure.
            device_drive = 0.0
            if sample is not None and not (telemetry and "body_pressure" in telemetry):
                valid_elapsed = min(elapsed, max(0.0, min(now, sample.expires_at) - self._last_step))
                device_drive = sample.limiting_pressure * valid_elapsed / elapsed
            if sample is not None and sample.expires_at <= now:
                self._device_input = None
            self._last_step = now
            telemetry = telemetry or {}
            projection = cognitive_projection or ()
            drive = (
                float(telemetry.get("body_pressure", device_drive) or 0.0)
                + float(telemetry.get("prediction_error", 0.0) or 0.0)
                + float(telemetry.get("attention_salience", 0.0) or 0.0)
            ) / 3.0
            new_state: list[float] = []
            for idx, value in enumerate(self._state):
                neighbor = self._state[idx - 1] if idx else self._state[-1]
                projected = projection[idx % len(projection)] if projection else 0.0
                oscillator = math.sin((self._tick * 0.07) + idx) * 0.015
                dx = (-0.12 * value) + (0.03 * neighbor) + (0.08 * drive) + (0.04 * projected) + oscillator
                new_state.append(max(-1.0, min(1.0, value + dx * elapsed)))
            self._state = new_state
            self._tick += 1
            return self.read(elapsed_s=elapsed)

    def current_device_input(self) -> DeviceFieldInput | None:
        with self._lock:
            sample = self._device_input
            return sample if sample is not None and sample.expires_at > self._clock() else None

    def read(self, *, elapsed_s: float = 0.0) -> ContinuousFieldPacket:
        with self._lock:
            clock_time = self._clock()
            state = tuple(round(float(value), 6) for value in self._state)
            sample = self._device_input
            if sample is not None and sample.expires_at <= clock_time:
                sample = None
            residue_payload = repr((self._tick, state[:8], round(clock_time - self._created, 3))).encode("utf-8")
            return ContinuousFieldPacket(
                tick=self._tick,
                timestamp=time.time(),
                monotonic_time=clock_time,
                state=state,
                elapsed_s=max(0.0, float(elapsed_s)),
                private_residue_hash=hashlib.sha256(residue_payload).hexdigest(),
                device_input=sample,
            )

    def get_phenomenal_packet(self) -> dict[str, Any]:
        packet = self.read()
        norm = math.sqrt(sum(value * value for value in packet.state))
        return {
            "tick": packet.tick,
            "field_norm": round(norm, 4),
            "elapsed_since_start_s": round(packet.monotonic_time - self._created, 4),
            "private_residue_hash": packet.private_residue_hash,
        }
