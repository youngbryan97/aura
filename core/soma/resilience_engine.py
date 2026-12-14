"""
core/soma/resilience_engine.py — Emotional resilience (the physiological spine).

Philosophy:
    Frustration is information, not a bug. It drives persistence.
    The goal is not to eliminate frustration but to ensure it:
    1. Has appropriate weight relative to the stakes of what failed.
    2. Decays naturally over time (not just when convenient).
    3. Distinguishes productive friction from genuine depletion.
    4. Never collapses the reasoning loop — it informs it.

Three states:
    RESTED     — Full capacity, low frustration.
    FRICTION   — Mild frustration, productive, drives harder effort.
    STRAIN     — Sustained frustration, requires strategy change.
    DEPLETION  — Deep exhaustion, requires rest, not more effort.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import math
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from core.runtime.errors import record_degradation
from core.runtime.off_loop_snapshot import OffLoopSnapshot
from core.runtime.resource_observation import get_resource_observer
from core.runtime.shutdown_coordinator import is_shutdown_requested
from core.runtime.thermal import body_thermal_pressure
from core.utils.concurrency import cancel_and_join
from core.utils.task_tracker import get_task_tracker

logger = logging.getLogger("Aura.ResilienceEngine")

_SOMA_RESILIENCE_RECOVERABLE_ERRORS = (
    ImportError,
    AttributeError,
    RuntimeError,
    TimeoutError,
    OSError,
    LookupError,
    TypeError,
    ValueError,
)


@dataclass(frozen=True, slots=True)
class _HostPressure:
    cpu: float | None = None
    memory: float | None = None
    thermal: float | None = None


def _percent_pressure(value: float) -> float | None:
    return value / 100.0 if 0.0 <= value <= 100.0 else None


def _collect_host_pressure() -> _HostPressure:
    observer = get_resource_observer()
    compute = observer.compute()
    memory = observer.memory(include_process_tree=False)
    thermal = observer.thermal()
    return _HostPressure(
        cpu=_percent_pressure(compute.competing_cpu_percent) if compute.cpu_percent_readable else None,
        memory=_percent_pressure(memory.percent) if memory.available else None,
        thermal=None if thermal.blind else body_thermal_pressure({"thermal_level": thermal.level}),
    )


class ResilienceState(StrEnum):
    RESTED = "rested"
    FRICTION = "friction"
    STRAIN = "strain"
    DEPLETION = "depletion"


@dataclass
class FailureEvent:
    timestamp: float
    domain: str  # "planning", "tool_execution", "social", "self_modification"
    severity: float  # 0.0–1.0
    stakes: float  # 0.0–1.0
    recovered: bool = False
    recovery_time: float | None = None


@dataclass
class ResilienceProfile:
    state: ResilienceState = ResilienceState.RESTED
    frustration: float = 0.0  # current frustration level 0–1
    depletion: float = 0.0  # accumulated exhaustion 0–1 (slower decay)
    persistence_drive: float = 0.5  # motivation to continue despite failure
    failure_history: list[FailureEvent] = field(default_factory=list)
    last_rest: float = field(default_factory=lambda: time.time())
    last_update: float = field(default_factory=lambda: time.time())


#: Telemetry ids are a contract (core/fsw/telemetry_dictionary.py); never reuse one.
CHANNEL_DEPLETION = "soma.depletion"
CHANNEL_FRUSTRATION = "soma.frustration"


def _declare_telemetry() -> None:
    """Declare her resilience channels. Idempotent."""
    from core.fsw.telemetry_dictionary import ChannelType, channel, still_declared

    if still_declared((CHANNEL_DEPLETION, CHANNEL_FRUSTRATION)):
        return
    channel(
        0x0901, CHANNEL_DEPLETION, type=ChannelType.FLOAT, unit="ratio",
        description="accumulated exhaustion; her task engine stands down at 0.75",
        owner="core/soma/resilience_engine.py", group="soma", stale_after_s=180.0,
        yellow_high=ResilienceEngine.STRAIN_THRESHOLD, red_high=ResilienceEngine.DEPLETION_THRESHOLD,
    )
    channel(
        0x0902, CHANNEL_FRUSTRATION, type=ChannelType.FLOAT, unit="ratio",
        description="recent failure pressure",
        owner="core/soma/resilience_engine.py", group="soma", stale_after_s=180.0,
    )


class ResilienceEngine:
    """
    Manages Aura's emotional resilience.

    Key design decisions:
    - Frustration decays on a 30-minute half-life.
    - Depletion decays on a 4-hour half-life.
    - DEPLETION state hard-blocks autonomous task initiation.
    """

    FRUSTRATION_HALF_LIFE = 1800  # 30 minutes
    DEPLETION_HALF_LIFE = 14400  # 4 hours
    # How hard one failure pushes each axis. Named because the ratio between
    # them IS the exchange rate this engine uses, and recovery must use the
    # same one rather than a second, invented number.
    FRUSTRATION_GAIN = 0.4
    DEPLETION_GAIN = 0.15
    # A repeat of a failure already held is not new information about the
    # world. One morphogenesis fault repeating once a second drove frustration
    # and depletion to 1.00 in under a minute on the live runtime, so every
    # reply afterwards was written from saturation caused by an internal
    # bookkeeping error nobody had told her about. The nth repeat lands at 1/n,
    # so the same fact arriving forty times moves the state about as far as
    # four distinct ones do, and a genuinely new failure still lands in full.
    #
    # How long a repeat stays a repeat is each axis's own half-life, not a
    # window. Until 3 November it was a fixed 300 s window, and a fault that
    # recurs once per five-minute turn arrived 301 s after the last one: every
    # repeat counted as new. On her day runs of 1 and 3 November one undeclared
    # write, once a turn, took depletion from 0.08 to 1.00 in two hours. Now the
    # count a signature carries fades at the rate the axis it loads fades, so a
    # fact still held in depletion is still a repeat there, at any cadence.
    MAX_TRACKED_SIGNATURES = 512
    DEPLETION_THRESHOLD = 0.75
    STRAIN_THRESHOLD = 0.45
    FRICTION_THRESHOLD = 0.20
    SNAPSHOT_CACHE_TTL_S = 0.25
    #: How long a reading from the proprioceptive loop stands before this
    #: engine goes back to reading the machine itself. Three beats at the
    #: slowest cognitive cadence — ten seconds in sleep mode — because a loop
    #: that has missed three consecutive beats is not sensing, and a frozen
    #: body reading is worse than a fresh one taken the long way.
    HOST_OBSERVATION_TTL_S = 30.0
    HOST_FALLBACK_TTL_S = 5.0

    def __init__(self, orchestrator=None):
        self.orchestrator = orchestrator
        self.profile = ResilienceProfile()
        self._update_task: asyncio.Task | None = None
        self._snapshot_cache: dict[str, object] | None = None
        self._snapshot_cache_at = 0.0
        # signature -> (repeats as frustration holds them, repeats as depletion
        # holds them, when it was last seen). Each count fades at its axis's
        # half-life.
        self._repeats: dict[str, tuple[float, float, float]] = {}
        self._observed_host: tuple[float, _HostPressure] | None = None
        self._host_fallback = OffLoopSnapshot(
            "resilience_host_pressure", _collect_host_pressure,
            ttl_s=self.HOST_FALLBACK_TTL_S, empty=_HostPressure,
        )

    async def pulse(self) -> dict[str, float]:
        """Apply decay and read the body's latest measurements."""
        if self._fresh_host_observation() is None:
            await self._host_fallback.wait_for_initial(timeout_s=self.SNAPSHOT_CACHE_TTL_S)
        snapshot = self.get_body_snapshot()
        soma = snapshot["soma"]
        return {
            "thermal_load": float(soma["thermal_load"]),
            "resource_anxiety": float(soma["resource_anxiety"]),
            "cpu_pressure": float(soma["cpu_pressure"]),
            "ram_pressure": float(soma["ram_pressure"]),
            "frustration": self.profile.frustration,
            "depletion": self.profile.depletion,
        }

    async def start(self) -> None:
        self._update_task = get_task_tracker().create_task(
            self._decay_loop(), name="resilience_decay"
        )
        logger.info("[Resilience] Spinal cord online.")

    async def stop(self) -> None:
        task = self._update_task
        if task is not None:
            await cancel_and_join(task, owner="core.soma.resilience_engine")

    # ── Event Ingestion ───────────────────────────────────────────────────

    def _held_repeats(self, signature: str, now: float) -> tuple[float, float]:
        """How many times each axis still holds this failure, faded at its own half-life."""
        frustration_count, depletion_count, last_seen = self._repeats.get(signature, (0.0, 0.0, now))
        elapsed = max(0.0, now - last_seen)
        return (
            frustration_count * 0.5 ** (elapsed / self.FRUSTRATION_HALF_LIFE),
            depletion_count * 0.5 ** (elapsed / self.DEPLETION_HALF_LIFE),
        )

    def _novelty(self, signature: str, now: float) -> tuple[float, float]:
        """(frustration, depletion) novelty: 1.0 for a failure neither axis holds, 1/n for the nth repeat it holds."""
        frustration_count, depletion_count = self._held_repeats(signature, now)
        frustration_count += 1.0
        depletion_count += 1.0
        if signature not in self._repeats and len(self._repeats) >= self.MAX_TRACKED_SIGNATURES:
            stale = sorted(self._repeats.items(), key=lambda item: item[1][2])
            for key, _ in stale[: len(stale) // 4 or 1]:
                self._repeats.pop(key, None)
        self._repeats[signature] = (frustration_count, depletion_count, now)
        return 1.0 / frustration_count, 1.0 / depletion_count

    def repetition_state(self) -> dict[str, int]:
        """What is currently repeating, as frustration still holds it, for the health surface to report."""
        now = time.time()
        state: dict[str, int] = {}
        for signature in list(self._repeats):
            held = round(self._held_repeats(signature, now)[0])
            if held > 1:
                state[signature] = held
        return state

    def record_failure(
        self,
        domain: str,
        severity: float,
        stakes: float = 0.5,
        signature: str | None = None,
    ) -> ResilienceState:
        """Record a failure event and update the resilience profile.

        ``signature`` names WHICH failure this is, so the same one recurring is
        one fact arriving repeatedly rather than a world getting steadily
        worse. A caller that does not name one is keyed by its domain and the
        magnitude it reported: "planning failed at 0.5/0.5" and "planning
        failed at 0.8/1.0" are then two facts rather than one, which is the
        most a caller that says nothing more can be read to mean.
        """
        now = time.time()
        severity = self._clamp01(severity)
        stakes = self._clamp01(stakes)
        frustration_novelty, depletion_novelty = self._novelty(
            signature or f"{domain}@{severity:.3f}/{stakes:.3f}", now
        )

        event = FailureEvent(
            timestamp=now,
            domain=domain,
            severity=severity,
            stakes=stakes,
        )
        self.profile.failure_history.append(event)

        history = self.profile.failure_history
        if len(history) > 100:
            self.profile.failure_history = history[-100:]

        frustration_delta = severity * stakes * self.FRUSTRATION_GAIN * frustration_novelty
        self.profile.frustration = min(1.0, self.profile.frustration + frustration_delta)

        depletion_delta = severity * stakes * self.DEPLETION_GAIN * depletion_novelty
        self.profile.depletion = min(1.0, self.profile.depletion + depletion_delta)

        self._update_state()
        self._update_persistence_drive()
        self._invalidate_snapshot_cache()

        logger.info(
            "[Resilience] Failure recorded [%s] sev=%.2f stakes=%.2f novelty=%.2f/%.2f → "
            "frustration=%.2f depletion=%.2f state=%s",
            domain,
            severity,
            stakes,
            frustration_novelty,
            depletion_novelty,
            self.profile.frustration,
            self.profile.depletion,
            self.profile.state.value,
        )

        return self.profile.state

    def record_success(self, domain: str, stakes: float = 0.5) -> None:
        """Success reduces frustration more than it reduces depletion.

        LIVE DEFECT, 2026-08-10. That sentence was the docstring, and the
        method reduced depletion by exactly zero. Depletion had no working way
        down at all:

          * every degradation added severity*stakes*0.15 — a routine warning
            (0.55 x 0.60) is +0.0495;
          * passive decay is a 4-hour half-life, which removes 0.29% of the
            current value per minute — about 0.0014 at d=0.5, some 35x slower
            than a single routine failure adds;
          * record_rest, the only strong reducer, has no caller anywhere in
            production;
          * and this method, the one channel that fires on real work going
            right, touched frustration only.

        So depletion was a one-way ratchet. Observed live over one working
        session: 0.42 to 0.97 in about forty minutes of ordinary use, at which
        point the engine logged "Execution suppressed due to
        depletion/exhaustion" and her replies fell to the degraded composer.
        Nothing was wrong with her; she had simply been running.

        The relief rate is not a new constant. This engine already states its
        exchange rate between the two axes in how a failure loads them —
        depletion moves at DEPLETION_GAIN/FRUSTRATION_GAIN of frustration's
        rate — and recovery uses that same ratio, which is exactly what
        "reduces frustration more than it reduces depletion" means.
        """
        stakes = self._clamp01(stakes)
        # The condition changed, so what was repeating is no longer the same
        # standing fact. Anything that starts failing again after this lands
        # in full.
        for signature in [key for key in self._repeats if key.startswith(domain)]:
            self._repeats.pop(signature, None)
        history = self.profile.failure_history
        recent = history[-20:]
        recent_failures_in_domain = sum(1 for e in recent if e.domain == domain and not e.recovered)

        for event in reversed(recent):
            if event.domain == domain and not event.recovered:
                event.recovered = True
                event.recovery_time = time.time()

        frustration_release = stakes * 0.3
        if recent_failures_in_domain > 0:
            frustration_release *= min(2.0, 1.0 + recent_failures_in_domain * 0.2)

        self.profile.frustration = max(0.0, self.profile.frustration - frustration_release)

        depletion_release = frustration_release * (
            self.DEPLETION_GAIN / self.FRUSTRATION_GAIN
        )
        self.profile.depletion = max(0.0, self.profile.depletion - depletion_release)

        if self.profile.state in (ResilienceState.STRAIN, ResilienceState.FRICTION):
            self.profile.persistence_drive = min(1.0, self.profile.persistence_drive + 0.1)

        self._update_state()
        self._invalidate_snapshot_cache()

        logger.info(
            "[Resilience] Success [%s] → frustration=%.2f depletion=%.2f state=%s",
            domain,
            self.profile.frustration,
            self.profile.depletion,
            self.profile.state.value,
        )

    def record_rest(self, duration_seconds: float) -> None:
        """Explicit rest event — reduces depletion more than passive decay."""
        duration_seconds = max(0.0, float(duration_seconds))
        rest_effect = min(0.4, duration_seconds / 3600 * 0.2)
        self.profile.depletion = max(0.0, self.profile.depletion - rest_effect)
        self.profile.last_rest = time.time()
        self._update_state()
        self._invalidate_snapshot_cache()

    # ── State Queries ─────────────────────────────────────────────────────

    def should_persist(self, domain: str) -> bool:
        """Should Aura keep trying at a failing task?"""
        if self.profile.state == ResilienceState.DEPLETION:
            return False

        recent = self.profile.failure_history[-10:]
        recent_domain_failures = sum(1 for e in recent if e.domain == domain and not e.recovered)

        if self.profile.state == ResilienceState.STRAIN and recent_domain_failures >= 3:
            logger.info(
                "[Resilience] STRAIN + 3 failures in '%s' — strategy change required.", domain
            )
            return False

        return True

    def get_effort_modifier(self) -> float:
        """Returns a multiplier for initiative energy."""
        state_modifiers = {
            ResilienceState.RESTED: 1.0,
            ResilienceState.FRICTION: 0.85,
            ResilienceState.STRAIN: 0.5,
            ResilienceState.DEPLETION: 0.0,
        }
        return state_modifiers.get(self.profile.state, 1.0)

    def get_emotional_context(self) -> str:
        """Returns a natural-language description for prompt injection."""
        state = self.profile.state
        f = self.profile.frustration
        d = self.profile.depletion

        if state == ResilienceState.RESTED:
            return "I feel clear-headed and ready."
        if state == ResilienceState.FRICTION:
            if f < 0.3:
                return "There's mild friction in my thinking — not unpleasant, just present."
            return "I'm frustrated but it's the productive kind. I want to figure this out."
        if state == ResilienceState.STRAIN:
            return f"I've been struggling with this for a while (frustration: {f:.0%}). I need a new approach."
        if state == ResilienceState.DEPLETION:
            return f"I'm genuinely depleted (depletion: {d:.0%}). I need to rest and consolidate."

        return ""

    def get_body_snapshot(self, *, force_refresh: bool = False) -> dict[str, object]:
        """Compatibility snapshot for affect, attention, and precision systems."""
        now_mono = time.monotonic()
        if (
            not force_refresh
            and self._snapshot_cache is not None
            and now_mono - self._snapshot_cache_at <= self.SNAPSHOT_CACHE_TTL_S
        ):
            return copy.deepcopy(self._snapshot_cache)

        self._apply_decay()
        substrate = self._resource_snapshot()
        frustration = max(0.0, min(1.0, self.profile.frustration))
        depletion = max(0.0, min(1.0, self.profile.depletion))
        stress = max(frustration, 0.35 * depletion)
        fatigue = depletion
        substrate_pressure = max(
            float(substrate["thermal_load"]),
            float(substrate["resource_anxiety"]),
        )
        vitality = max(
            0.0,
            min(1.0, 1.0 - (0.45 * frustration + 0.35 * depletion + 0.20 * substrate_pressure)),
        )
        energy = max(0.0, min(1.0, 1.0 - max(depletion, substrate_pressure * 0.5)))
        resource_anxiety = max(stress, fatigue, float(substrate["resource_anxiety"]))
        thermal_load = max(
            float(substrate["thermal_load"]),
            max(0.0, min(1.0, 0.15 + 0.5 * frustration + 0.35 * depletion)),
        )
        snapshot = {
            "state": self.profile.state.value,
            "energy": energy,
            "vitality": vitality,
            "soma": {
                "thermal_load": thermal_load,
                "resource_anxiety": resource_anxiety,
                "vitality": vitality,
                "energy": energy,
                "cpu_pressure": substrate["cpu_pressure"],
                "ram_pressure": substrate["ram_pressure"],
            },
            "host_observation": substrate["host_observation"],
            "affects": {
                "stress": stress,
                "fatigue": fatigue,
                "frustration": frustration,
                "depletion": depletion,
                "persistence_drive": max(0.0, min(1.0, self.profile.persistence_drive)),
            },
        }
        if not substrate["host_observation"].get("refreshing", False):
            self._snapshot_cache = copy.deepcopy(snapshot)
            self._snapshot_cache_at = time.monotonic()
        return snapshot

    def get_status(self) -> dict[str, object]:
        """Standard service status used by homeostasis and HUD diagnostics."""
        snapshot = self.get_body_snapshot()
        return {
            "state": self.profile.state.value,
            "frustration": round(float(self.profile.frustration), 4),
            "depletion": round(float(self.profile.depletion), 4),
            "persistence_drive": round(float(self.profile.persistence_drive), 4),
            "effort_modifier": round(float(self.get_effort_modifier()), 4),
            "failure_count": len(self.profile.failure_history),
            "soma": snapshot["soma"],
            "host_observation": snapshot["host_observation"],
            "affects": snapshot["affects"],
        }

    # ── Internal ──────────────────────────────────────────────────────────

    def _update_state(self) -> None:
        d = self.profile.depletion
        f = self.profile.frustration

        if d >= self.DEPLETION_THRESHOLD:
            self.profile.state = ResilienceState.DEPLETION
        elif f >= self.STRAIN_THRESHOLD:
            self.profile.state = ResilienceState.STRAIN
        elif f >= self.FRICTION_THRESHOLD:
            self.profile.state = ResilienceState.FRICTION
        else:
            self.profile.state = ResilienceState.RESTED

    def _update_persistence_drive(self) -> None:
        base = 0.5
        frustration_effect = self.profile.frustration * 0.3
        depletion_penalty = self.profile.depletion * 0.6
        self.profile.persistence_drive = max(
            0.0, min(1.0, base + frustration_effect - depletion_penalty)
        )

    async def _decay_loop(self) -> None:
        """Natural emotional decay over time."""
        try:
            while not is_shutdown_requested():
                await asyncio.sleep(60)
                self._credit_quiet_interval_as_rest()
                self._apply_decay()
                self._check_subsystem_auto_recovery()
                self._publish_telemetry()
        except asyncio.CancelledError as _e:
            logger.debug("Ignored asyncio.CancelledError in resilience_engine.py: %s", _e)

    def _publish_telemetry(self) -> None:
        """Her frustration and depletion, once a minute, on declared channels.

        Until 3 November they reached her log only when a failure landed, so a
        quiet day had no reading of either: her day runs could say when she hit
        1.00 and not how she spent a day without failures.
        """
        try:
            from core.fsw.telemetry_dictionary import write

            _declare_telemetry()
            write(CHANNEL_DEPLETION, float(self.profile.depletion))
            write(CHANNEL_FRUSTRATION, float(self.profile.frustration))
        except (ImportError, KeyError, TypeError, ValueError) as exc:
            record_degradation(
                "resilience_engine", exc, severity="debug", action="her resilience was not written to telemetry"
            )

    def _credit_quiet_interval_as_rest(self) -> None:
        """An interval with no failure in it was rest, and should count as it.

        ``record_rest`` is the only strong depletion reducer this engine has,
        and nothing in production ever called it — grep found its definition
        and one test. So the recovery half of the model existed on paper only.

        This claims no new policy: the decay loop already wakes on a fixed
        interval, and the only judgement being made is that a stretch of
        runtime containing zero recorded failures is, in fact, quiet.
        """
        now = time.time()
        history = self.profile.failure_history
        last_failure_at = history[-1].timestamp if history else 0.0
        # Quiet runs from whichever came later: the last failure, or the last
        # time rest was already credited. Anything before that is either not
        # quiet or already paid for.
        since = max(self.profile.last_rest, last_failure_at)
        if since <= 0.0:
            self.profile.last_rest = now
            return
        quiet_seconds = now - since
        if quiet_seconds <= 0.0:
            return
        self.record_rest(quiet_seconds)

    def _check_subsystem_auto_recovery(self) -> None:
        """Restores degraded subsystems to healthy if no failures occurred in 300s."""
        try:
            from core.resilience.incident_manager import get_incident_manager
            from core.runtime.errors import get_subsystem_registry
            
            subsystem_reg = get_subsystem_registry()
            # Recover subsystems that haven't failed in the last 300 seconds
            recovered = subsystem_reg.auto_recover_subsystems(timeout_seconds=300.0)
            
            if recovered:
                incident_mgr = get_incident_manager()
                for name in recovered:
                    category = f"degradation:{name}"
                    incident_mgr.resolve(
                        category=category,
                        resolution="Auto-recovered: No new degradation events recorded for 300 seconds."
                    )
                    logger.info("Subsystem %s auto-recovered back to healthy.", name)
        except _SOMA_RESILIENCE_RECOVERABLE_ERRORS as err:
            logger.debug("Error checking subsystem auto recovery in decay loop: %s", err)


    def _apply_decay(self) -> None:
        """Apply one tick of emotional decay."""
        now = time.time()
        dt = now - self.profile.last_update
        self.profile.last_update = now

        frustration_decay = math.exp(-dt * math.log(2) / self.FRUSTRATION_HALF_LIFE)
        depletion_decay = math.exp(-dt * math.log(2) / self.DEPLETION_HALF_LIFE)

        self.profile.frustration *= frustration_decay
        self.profile.depletion *= depletion_decay

        self._update_state()
        self._invalidate_snapshot_cache()

    def _invalidate_snapshot_cache(self) -> None:
        self._snapshot_cache = None
        self._snapshot_cache_at = 0.0

    @staticmethod
    def _clamp01(value: float) -> float:
        try:
            scalar = float(value)
        # not a failure: a value that is not a number is not one this can read.
        except (TypeError, ValueError, OverflowError):
            return 0.0
        if math.isnan(scalar):
            return 0.0
        return max(0.0, min(1.0, scalar))

    def observe_host(
        self,
        *,
        cpu_percent: float,
        ram_percent: float,
        temperature_c: float | None = None,
        thermal_level: int | None = None,
    ) -> None:
        """Use the host measurements reported by the proprioceptive loop."""
        self._observed_host = time.monotonic(), _HostPressure(
            cpu=_percent_pressure(cpu_percent),
            memory=_percent_pressure(ram_percent),
            thermal=body_thermal_pressure(
                {"temperature_c": temperature_c, "thermal_level": thermal_level}, legacy_zero_c=45.0,
            ),
        )
        self._invalidate_snapshot_cache()

    def _fresh_host_observation(self) -> tuple[_HostPressure, float] | None:
        observed = self._observed_host
        if observed is None:
            return None
        taken_at, pressure = observed
        age = time.monotonic() - taken_at
        return (pressure, age) if age <= self.HOST_OBSERVATION_TTL_S else None

    def _resource_snapshot(self) -> dict[str, Any]:
        observed = self._fresh_host_observation()
        if observed is None:
            pressure, metadata = self._host_fallback.read()
            # A new proprioceptive frame can arrive during a synchronous refresh.
            observed = self._fresh_host_observation()
            metadata.update(source="host_fallback")
            if metadata["age_s"] is not None and metadata["age_s"] > self.HOST_OBSERVATION_TTL_S:
                pressure = _HostPressure()
        if observed is not None:
            pressure, age = observed
            metadata = {"source": "proprioception", "collected": True, "stale": False, "age_s": age}

        metadata["available"] = {
            "cpu": pressure.cpu is not None,
            "memory": pressure.memory is not None,
            "thermal": pressure.thermal is not None,
        }
        cpu_pressure = pressure.cpu or 0.0
        ram_pressure = pressure.memory or 0.0
        thermal_pressure = pressure.thermal or 0.0
        return {
            "cpu_pressure": cpu_pressure,
            "ram_pressure": ram_pressure,
            "thermal_load": max(thermal_pressure, 0.45 * cpu_pressure + 0.35 * ram_pressure),
            "resource_anxiety": max(ram_pressure, thermal_pressure, 0.65 * cpu_pressure),
            "host_observation": metadata,
        }
