"""Measured hardware headroom, discretionary allocation, and affect feedback."""
from __future__ import annotations

import asyncio
import inspect
import logging
import math
import time
from dataclasses import dataclass
from typing import Any

from core.exceptions import ContainerError
from core.runtime.component_health import ComponentHealth, observe_scheduled_check
from core.runtime.errors import FallbackClassification, Severity, record_degradation
from core.runtime.lockdep import checked_async_lock
from core.runtime.resource_observation import get_resource_observer
from core.utils.concurrency import cancel_and_join
from core.utils.task_tracker import get_task_tracker

logger = logging.getLogger("Aura.ComputeOrchestrator")

COMPUTE_RECOVERABLE_ERRORS = (
    AttributeError,
    ContainerError,
    ImportError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
)


def _record_compute_degradation(
    error: BaseException,
    *,
    action: str,
    severity: Severity = "warning",
    extra: dict[str, Any] | None = None,
) -> None:
    record_degradation(
        "compute_orchestrator",
        error,
        severity=severity,
        action=action,
        classification=FallbackClassification.SAFE_FALLBACK,
        receipt_required=False,
        extra=extra,
    )

# ── Thresholds ────────────────────────────────────────────────────────────────

CPU_CRITICAL = 90.0  # % — throttle everything
CPU_HIGH = 75.0  # % — reduce background tasks
CPU_NORMAL = 50.0  # % — full operation
RAM_CRITICAL = 90.0  # % — emergency conservation
RAM_HIGH = 80.0  # % — reduce context depth
THERMAL_CRITICAL_LEVEL = 3  # canonical platform thermal state
UPDATE_INTERVAL = 15.0  # seconds between resource checks
# What to assume when the host cannot be sampled at all.
#
# These were 40.0 and 50.0 and the degradation called them "conservative".
# They are not: CPU_NORMAL is 50.0 and means FULL OPERATION, so an
# unmeasurable host was being treated as comfortably idle and every
# reduction below stayed switched off during exactly the pressure nobody
# could read. Anchored to the named thresholds rather than picked: one step
# into the reduce-background band, so an unobserved host behaves like a busy
# one without behaving like a critical one.
DEFAULT_CPU_PCT = CPU_HIGH
DEFAULT_RAM_PCT = RAM_HIGH
MIN_TOKEN_MULTIPLIER = 0.25
MAX_TOKEN_MULTIPLIER = 1.5
CONSERVATION_CONTEXT_DEPTH = 0.5


@dataclass
class ResourceState:
    cpu_pct: float
    ram_pct: float
    temp_c: float | None
    hedonic_score: float
    token_multiplier: float       # from HedoniGradient
    background_tasks_allowed: int # how many background tasks can run
    context_depth_factor: float   # 0.5 (minimal) to 1.5 (deep)
    thermal_ok: bool | None
    thermal_level: int | None = None
    observation_source: str = "unavailable"
    timestamp: float = 0.0

    def __post_init__(self):
        self.timestamp = time.time()

    @property
    def is_critical(self) -> bool:
        return (self.cpu_pct > CPU_CRITICAL or self.ram_pct > RAM_CRITICAL
                or self.thermal_ok is False)

    @property
    def resource_anxiety(self) -> float:
        """0=relaxed, 1=maximal anxiety — fed to affect system."""
        cpu_contrib = max(0, (self.cpu_pct - CPU_NORMAL) / (CPU_CRITICAL - CPU_NORMAL))
        ram_contrib = max(0, (self.ram_pct - RAM_HIGH) / (RAM_CRITICAL - RAM_HIGH))
        thermal_contrib = 0.5 if self.thermal_ok is False else 0.0
        return min(1.0, (cpu_contrib + ram_contrib + thermal_contrib) / 2)

    def to_context_block(self) -> str:
        anxiety = round(self.resource_anxiety, 2)
        state = ("critical" if self.is_critical
                 else "strained" if anxiety > 0.4 else "nominal")
        return (
            f"## COMPUTE STATE\n"
            f"- Resources: {state} (CPU {self.cpu_pct:.0f}%, RAM {self.ram_pct:.0f}%)\n"
            f"- Cognitive depth: {self.context_depth_factor:.2f}x\n"
            f"- Background capacity: {self.background_tasks_allowed} tasks"
        )


class ComputeOrchestrator:
    """
    Monitors system resources and allocates compute to Aura's subsystems
    based on hedonic state and resource availability.

    The key connection: HedoniGradient determines what Aura *wants* to use;
    ComputeOrchestrator determines what's *available* and reconciles the two.
    """

    def __init__(self):
        self._state: ResourceState | None = None
        self._last_update: float = 0.0
        self._updated_at_monotonic = 0.0
        self._sample_lock = checked_async_lock("agency.compute_orchestrator.sample")
        self._task: asyncio.Task[Any] | None = None
        self._started = False
        self._health = ComponentHealth(None, "no compute sample has been taken yet")
        self._thermal_level: int | None = None
        self._observation_source = "unavailable"
        self._host_observed = False
        self._anxiety_ema: float = 0.0
        self._throttle_count: int = 0
        self._affect_delivery_failures: int = 0
        self._last_affect_delivery_error: str | None = None
        self._last_resource_sample_error: str | None = None
        self._thermal_sensor_available: bool | None = None
        logger.info("ComputeOrchestrator constructed.")

    # ── Public API ────────────────────────────────────────────────────────

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._started = True
        self._task = get_task_tracker().create_task(self._run(), name="compute_orchestrator.sampler")

    async def stop(self) -> None:
        self._started = False
        if self._task is not None:
            await cancel_and_join(self._task, owner="core.agency.compute_orchestrator")

    async def _run(self) -> None:
        while self._started:
            try:
                await self.update()
            except COMPUTE_RECOVERABLE_ERRORS as exc:
                self._health = ComponentHealth(None, f"compute sampling failed: {type(exc).__name__}")
                _record_compute_degradation(exc, action="kept the compute sampler running after a failed reading")
            await asyncio.sleep(UPDATE_INTERVAL)

    async def update(self) -> ResourceState:
        """Sample one hardware observation and report the allocation it supports."""
        async with self._sample_lock:
            if (self._state is not None and
                    time.monotonic() - self._updated_at_monotonic < UPDATE_INTERVAL):
                return self._state
            cpu, ram, temp = await self._sample_resources()
            hedonic, token_mult = self._read_hedonic_allocation()
            sampled_at = time.monotonic()
            thermal_ok = None if self._thermal_level is None else self._thermal_level < THERMAL_CRITICAL_LEVEL
            readable = self._host_observed and self._last_resource_sample_error is None and thermal_ok is not None
            critical = cpu > CPU_CRITICAL or ram > RAM_CRITICAL or thermal_ok is False
            if critical or not readable:
                token_mult = min(token_mult, 1.0)
                context_depth = CONSERVATION_CONTEXT_DEPTH
            else:
                if cpu > CPU_HIGH or ram > RAM_HIGH:
                    token_mult = min(token_mult, 1.0)
                context_depth = self._compute_depth(cpu, ram, hedonic, token_mult)
            state = ResourceState(
                cpu_pct=cpu, ram_pct=ram, temp_c=temp,
                hedonic_score=hedonic,
                token_multiplier=token_mult,
                background_tasks_allowed=self._compute_bg_tasks(cpu, ram, hedonic) if readable and thermal_ok else 0,
                context_depth_factor=context_depth,
                thermal_ok=thermal_ok, thermal_level=self._thermal_level,
                observation_source=self._observation_source,
            )
            self._state = state
            self._last_update = state.timestamp
            self._updated_at_monotonic = sampled_at
            if not self._host_observed:
                self._health = ComponentHealth(None, "the compute allocation has no host observation")
            elif not readable:
                self._health = ComponentHealth(None, self._last_resource_sample_error or "no current thermal reading")
            else:
                self._health = ComponentHealth(
                    1.0, "hardware readings reached the compute allocation",
                    sampled_at=sampled_at, valid_until=sampled_at + 2 * UPDATE_INTERVAL,
                    measurement_source="host:compute_orchestrator",
                )
                self._anxiety_ema = 0.85 * self._anxiety_ema + 0.15 * state.resource_anxiety
                if self._anxiety_ema > 0.5:
                    self._push_anxiety_to_affect(self._anxiety_ema)
            if state.is_critical:
                self._throttle_count += 1
            return state

    @property
    def current_state(self) -> ResourceState | None:
        return self._state

    def get_token_multiplier(self) -> float:
        """Current token budget multiplier — applied to max_tokens."""
        if (state := self._state) is not None:
            return state.token_multiplier if self.observe_health().score == 1.0 else min(state.token_multiplier, 1.0)
        return 1.0

    def get_context_depth(self) -> float:
        """Current context depth factor — applied to memory retrieval."""
        if (state := self._state) is not None:
            return state.context_depth_factor if self.observe_health().score == 1.0 else CONSERVATION_CONTEXT_DEPTH
        return 1.0

    def can_run_background_task(self) -> bool:
        """Whether a new background task can be launched."""
        state = self._state
        return bool(state is not None and self.observe_health().score == 1.0
                    and state.background_tasks_allowed > 0)

    def get_context_block(self) -> str:
        if self._state:
            observation = self.observe_health()
            if observation.score == 1.0:
                return self._state.to_context_block()
            return f"Compute allocation is conserving resources. Current hardware evidence is unavailable: {observation.reason}."
        return ""

    def is_alive(self) -> bool:
        """Return whether compute orchestration can still produce safe allocations."""
        return self.observe_health().score == 1.0

    def observe_health(self) -> ComponentHealth:
        return observe_scheduled_check(
            self._task, expected_to_run=self._started, enabled=True, observation=self._health,
        )

    def health_reason(self) -> str:
        return self.observe_health().reason

    def last_sample_at(self) -> float:
        return self._last_update if self._health.score is not None else 0.0

    def get_status(self) -> dict[str, Any]:
        """Machine-readable liveness and allocation report for health probes."""
        state = self._state
        health = self.observe_health()
        return {
            "alive": health.score == 1.0,
            "health_score": health.score,
            "health_reason": health.reason,
            "allocation_current": health.score == 1.0,
            "last_update": self._last_update,
            "throttle_count": self._throttle_count,
            "anxiety_ema": round(self._anxiety_ema, 4),
            "affect_delivery_failures": self._affect_delivery_failures,
            "last_affect_delivery_error": self._last_affect_delivery_error,
            "last_resource_sample_error": self._last_resource_sample_error,
            "thermal_sensor_available": self._thermal_sensor_available,
            "state": None
            if state is None
            else {
                "cpu_pct": state.cpu_pct,
                "ram_pct": state.ram_pct,
                "temp_c": state.temp_c,
                "hedonic_score": state.hedonic_score,
                "token_multiplier": state.token_multiplier,
                "background_tasks_allowed": state.background_tasks_allowed,
                "context_depth_factor": state.context_depth_factor,
                "thermal_ok": state.thermal_ok,
                "thermal_level": state.thermal_level,
                "observation_source": state.observation_source,
                "resource_anxiety": state.resource_anxiety,
                "is_critical": state.is_critical,
                "timestamp": state.timestamp,
            },
        }

    # ── Resource sampling ─────────────────────────────────────────────────

    async def _sample_resources(self) -> tuple[float, float, float | None]:
        observer = get_resource_observer()
        self._observation_source = observer.provenance.source.value
        self._host_observed = observer.provenance.host_observed
        self._last_resource_sample_error = None
        cpu, ram = DEFAULT_CPU_PCT, DEFAULT_RAM_PCT
        try:
            compute, memory = await asyncio.to_thread(lambda: (observer.compute(), observer.memory()))
            if compute.cpu_percent_readable and 0.0 <= compute.cpu_percent <= 100.0:
                cpu = float(compute.cpu_percent)
            else:
                self._last_resource_sample_error = "CPU utilization was not measured"
            if memory.available and 0.0 <= memory.percent <= 100.0:
                ram = float(memory.percent)
            else:
                self._last_resource_sample_error = "host memory pressure was not measured"
            self._host_observed = self._host_observed and (
                compute.provenance.host_observed and memory.provenance.host_observed
            )
        except COMPUTE_RECOVERABLE_ERRORS as exc:
            self._last_resource_sample_error = f"{type(exc).__name__}: {exc}"
            _record_compute_degradation(exc, action="compute or memory reading unavailable")

        self._thermal_level = None
        try:
            thermal = await asyncio.to_thread(observer.thermal)
            if thermal.available and 0 <= thermal.level <= THERMAL_CRITICAL_LEVEL:
                self._thermal_level = thermal.level
                self._host_observed = self._host_observed and thermal.provenance.host_observed
        except (*COMPUTE_RECOVERABLE_ERRORS, NotImplementedError) as exc:
            if self._thermal_sensor_available is not False:
                _record_compute_degradation(
                    exc, action="continued resource allocation without thermal sensor data", severity="debug",
                )
        self._thermal_sensor_available = self._thermal_level is not None
        # The platform reports a pressure level. The old psutil compatibility
        # surface invented a temperature in degrees for that same level.
        return cpu, ram, None

    def _read_hedonic_allocation(self) -> tuple[float, float]:
        hedonic = 0.5
        token_mult = 1.0
        try:
            from core.consciousness.hedonic_gradient import get_hedonic_gradient

            gradient = get_hedonic_gradient()
            allocation = getattr(gradient, "allocation", None)
            if allocation:
                hedonic = self._coerce_unit_value(
                    getattr(gradient, "score", getattr(allocation, "hedonic_score", hedonic)),
                    label="hedonic_score",
                    default=hedonic,
                )
                token_mult = self._coerce_token_multiplier(
                    getattr(allocation, "token_multiplier", token_mult)
                )
        except COMPUTE_RECOVERABLE_ERRORS as exc:
            _record_compute_degradation(
                exc,
                action="used neutral hedonic allocation while causal hedonic gradient was unavailable",
                extra={"hedonic_score": hedonic, "token_multiplier": token_mult},
            )
            logger.debug("Hedonic allocation unavailable: %s", exc)

        return hedonic, token_mult

    def _coerce_unit_value(self, value: Any, *, label: str, default: float) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            _record_compute_degradation(
                exc,
                action=f"replaced invalid {label} with neutral default",
                extra={"sample": repr(value), "default": default},
            )
            return default

        if not math.isfinite(number):
            _record_compute_degradation(
                ValueError(f"non-finite {label}: {number!r}"),
                action=f"replaced non-finite {label} with neutral default",
                extra={"sample": repr(value), "default": default},
            )
            return default

        return max(0.0, min(1.0, number))

    def _coerce_token_multiplier(self, value: Any) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            _record_compute_degradation(
                exc,
                action="replaced invalid hedonic token multiplier with neutral default",
                extra={"sample": repr(value), "default": 1.0},
            )
            return 1.0

        if not math.isfinite(number):
            _record_compute_degradation(
                ValueError(f"non-finite token multiplier: {number!r}"),
                action="replaced non-finite hedonic token multiplier with neutral default",
                extra={"sample": repr(value), "default": 1.0},
            )
            return 1.0

        return max(MIN_TOKEN_MULTIPLIER, min(MAX_TOKEN_MULTIPLIER, number))

    # ── Allocation computation ────────────────────────────────────────────

    def _compute_bg_tasks(self, cpu: float, ram: float, hedonic: float) -> int:
        if cpu > CPU_CRITICAL or ram > RAM_CRITICAL:
            return 0
        if cpu > CPU_HIGH or ram > RAM_HIGH:
            return 1
        # Scale by hedonic: flourishing → more parallel capacity
        base = 2
        bonus = int(hedonic * 3)
        return min(8, base + bonus)

    def _compute_depth(self, cpu: float, ram: float, hedonic: float,
                        token_mult: float) -> float:
        if cpu > CPU_CRITICAL:
            return 0.5
        if cpu > CPU_HIGH:
            return 0.75
        # Combine resource headroom with hedonic state
        resource_headroom = 1.0 - (cpu / 100.0) * 0.5 - (ram / 100.0) * 0.2
        hedonic_floor = 0.85 + (hedonic * 0.3)
        return max(0.5, min(1.5, resource_headroom * token_mult * hedonic_floor))

    def _push_anxiety_to_affect(self, anxiety: float) -> bool:
        try:
            from core.container import ServiceContainer

            affect = ServiceContainer.get("affect_engine", default=None)
            if affect is None or not hasattr(affect, "apply_stimulus"):
                _record_compute_degradation(
                    LookupError("affect_engine.apply_stimulus unavailable"),
                    action="kept compute throttles active without affect feedback because affect stimulus path is unavailable",
                    severity="warning",
                    extra={"anxiety": anxiety},
                )
                return False

            result = affect.apply_stimulus("resource_strain", anxiety * 5)
            if inspect.isawaitable(result):
                delivery = self._observe_affect_delivery(result)
                try:
                    get_task_tracker().track(
                        delivery,
                        name="ComputeOrchestrator.affect_anxiety",
                    )
                except COMPUTE_RECOVERABLE_ERRORS:
                    close = getattr(delivery, "close", None)
                    if callable(close):
                        close()
                    raise
            else:
                self._affect_delivery_failures = 0
                self._last_affect_delivery_error = None
            return True
        except COMPUTE_RECOVERABLE_ERRORS as exc:
            self._affect_delivery_failures += 1
            self._last_affect_delivery_error = f"{type(exc).__name__}: {exc}"
            _record_compute_degradation(
                exc,
                action="recorded failed resource-anxiety affect delivery and preserved compute throttle state",
                extra={"anxiety": anxiety, "failures": self._affect_delivery_failures},
            )
            logger.debug("Affect anxiety delivery unavailable: %s", exc)
            return False

    async def _observe_affect_delivery(self, awaitable: Any) -> None:
        try:
            await awaitable
        except asyncio.CancelledError:
            raise
        except COMPUTE_RECOVERABLE_ERRORS as exc:
            self._affect_delivery_failures += 1
            self._last_affect_delivery_error = f"{type(exc).__name__}: {exc}"
            _record_compute_degradation(
                exc,
                action="captured asynchronous affect anxiety delivery failure and left compute throttles active",
                extra={"failures": self._affect_delivery_failures},
            )
            logger.debug("Async affect anxiety delivery failed: %s", exc)
        else:
            self._affect_delivery_failures = 0
            self._last_affect_delivery_error = None


# ── Singleton ─────────────────────────────────────────────────────────────────

_orchestrator: ComputeOrchestrator | None = None


def get_compute_orchestrator() -> ComputeOrchestrator:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = ComputeOrchestrator()
    return _orchestrator
