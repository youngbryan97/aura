"""Autopoiesis Engine -- Self-Maintaining Living System
=======================================================
Autopoiesis (Greek: auto = self, poiesis = creation) is the property of a
living system that continuously regenerates and maintains itself.

This module gives Aura the ability to monitor its own health and attempt
repairs without human intervention.  Think of it as an immune system for
the codebase: it watches for signs of illness, recognizes patterns it has
seen before, and applies the least-invasive fix that has worked in the past.

The engine runs a continuous background loop (every 10 seconds by default).
Each tick:
    1. Polls every registered component's health function.
    2. Detects degradation trends (health declining over several ticks).
    3. Clusters related failures and recognizes recurring error signatures.
    4. Selects a repair strategy and -- with governance approval -- executes it.
    5. Manages an "energy" budget so the system can shed load when exhausted.

All repair actions are governed by the Unified Will.  Nothing changes without
a WillDecision that says PROCEED.

Typical usage:
    engine = get_autopoiesis_engine()
    engine.register_component("memory_engine", lambda: memory.health_score())
    await engine.start()           # begins background monitoring
    print(engine.get_vitality())   # 0.0 - 1.0

Design invariants:
    - Singleton: exactly one engine per process (via get_autopoiesis_engine).
    - Thread-safe: all shared state is protected by asyncio.Lock.
    - Bounded memory: repair history is capped at 200 entries.
    - Governance-gated: every repair goes through the Unified Will.
    - Escalation path: repeated failures surface to the human operator.
"""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import logging
import math
import time
from collections import Counter, defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from core.runtime.component_health import ComponentHealth, HealthProbe
from core.runtime.errors import FallbackClassification, record_degradation
from core.runtime.lockdep import checked_lock
from core.runtime.recovery_effect import RecoveryEffect, RepairDisposition, RepairStrategy
from core.runtime.shared_read import SharedRead, SharedReadBusy
from core.utils.concurrency import cancel_and_join
from core.utils.task_tracker import get_task_tracker

logger = logging.getLogger("Aura.Autopoiesis")

_AUTOPOIESIS_RECOVERABLE_ERRORS = (
    OSError,
    ConnectionError,
    TimeoutError,
    asyncio.TimeoutError,
    RuntimeError,
    AttributeError,
    TypeError,
    ValueError,
)


def _record_autopoiesis_degradation(
    exc: BaseException,
    *,
    action: str,
    severity: str = "warning",
    extra: dict[str, Any] | None = None,
) -> None:
    record_degradation(
        "autopoiesis",
        exc,
        severity=severity,
        action=action,
        classification=FallbackClassification.SAFE_FALLBACK,
        receipt_required=True,
        extra=extra,
    )

__all__ = [
    "AutopoiesisEngine",
    "RepairStrategy",
    "RepairResult",
    "ComponentSnapshot",
    "ErrorSignature",
    "get_autopoiesis_engine",
]


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

# Strategy escalation order -- the engine walks this list.
_ESCALATION_ORDER: list[RepairStrategy] = [
    RepairStrategy.HEAL,
    RepairStrategy.CLEAR_CACHE,
    RepairStrategy.REDUCE_LOAD,
    RepairStrategy.RESTART_COMPONENT,
    RepairStrategy.RESTORE_CHECKPOINT,
    RepairStrategy.ISOLATE,
]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ComponentSnapshot:
    """A single health reading for one component at one moment in time.

    These snapshots are the raw material for trend detection.  The engine
    keeps a sliding window of the last N snapshots per component.
    """
    component: str
    health: float           # 0.0 (dead) to 1.0 (perfect)
    error_count: int        # errors logged since last snapshot
    timestamp: float = field(default_factory=lambda: time.time())
    sampled_at: float | None = None


@dataclass
class ErrorSignature:
    """A fingerprint for a specific kind of error.

    Two errors share a signature when they have the same exception type AND
    originate from the same component.  This lets the engine say "I have seen
    this exact problem before" without comparing full stack traces.
    """
    exception_type: str
    component: str
    fingerprint: str        # SHA-256 of (exception_type + component)
    first_seen: float = 0.0
    last_seen: float = 0.0
    occurrence_count: int = 0
    resolved: bool = False
    resolution_strategy: RepairStrategy | None = None

    @staticmethod
    def make_fingerprint(exception_type: str, component: str) -> str:
        key = f"{exception_type}:{component}"
        return hashlib.sha256(key.encode()).hexdigest()[:16]


@dataclass
class RepairResult:
    """The outcome of a single repair attempt.

    Every repair -- whether it succeeded, was denied by governance, or failed
    outright -- produces one of these.  They feed the engine's memory of what
    works and what does not.
    """
    component: str
    strategy: RepairStrategy
    success: bool
    health_before: float | None
    health_after: float | None
    timestamp: float = field(default_factory=lambda: time.time())
    governance_approved: bool = True
    error_message: str = ""
    duration_ms: float = 0.0
    effect: RecoveryEffect | None = None
    finished_at_monotonic: float | None = None
    before_observation: ComponentHealth | None = None
    disposition: RepairDisposition = RepairDisposition.EXECUTED
    evidence_unavailable: bool = False

    @property
    def health_delta(self) -> float | None:
        """How much health changed.  Positive means improvement."""
        if self.health_before is None or self.health_after is None:
            return None
        return self.health_after - self.health_before


@dataclass(slots=True)
class _RepairBinding:
    """The retry evidence for one registration of an action and its observer."""

    latest: RepairResult | None = None
    recovered_signatures: set[str] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class _FaultObservation:
    fingerprint: str
    latest_occurrence: tuple[str, str, float]
    prior_strategy: RepairStrategy | None


@dataclass(frozen=True, slots=True)
class _RepairInFlight:
    component: str
    strategy: RepairStrategy
    binding: _RepairBinding
    task: asyncio.Task[RepairResult]


@dataclass
class _CascadeCluster:
    """A group of errors that fired within a short time window.

    When component A fails and components B and C fail within seconds,
    the engine groups them into a cascade cluster.  This lets it target
    the root cause (A) instead of chasing symptoms (B and C).
    """
    root_component: str
    affected_components: set[str] = field(default_factory=set)
    error_signatures: list[str] = field(default_factory=list)
    detected_at: float = field(default_factory=lambda: time.time())


# ---------------------------------------------------------------------------
# Core engine
# ---------------------------------------------------------------------------

def _health_observation(reading: Any) -> ComponentHealth:
    if inspect.iscoroutine(reading):
        reading.close()
    if inspect.isawaitable(reading):
        return ComponentHealth(None, "a synchronous health provider returned an awaitable")
    return ComponentHealth.from_score(reading)


def _read_sync_health(probe: HealthProbe) -> ComponentHealth | Exception:
    if inspect.iscoroutinefunction(probe):
        return ComponentHealth(None, "the health measurement requires asynchronous observation")
    try:
        return _health_observation(probe())
    except (*_AUTOPOIESIS_RECOVERABLE_ERRORS, StopIteration) as exc:
        return exc


async def _sample_health(probe: HealthProbe) -> tuple[float, ComponentHealth | Exception]:
    if inspect.iscoroutinefunction(probe):
        started = time.monotonic()
        try:
            observation = await probe()
        except _AUTOPOIESIS_RECOVERABLE_ERRORS as exc:
            return started, exc
        if not isinstance(observation, ComponentHealth):
            return started, ComponentHealth(None, "the asynchronous health provider returned no typed observation")
        return started, observation

    def measure() -> tuple[float, ComponentHealth | Exception]:
        return time.monotonic(), _read_sync_health(probe)

    return await asyncio.to_thread(measure)


class AutopoiesisEngine:
    """The self-maintenance engine for the Aura system.

    This is the heart of the immune system.  It continuously monitors health,
    detects degradation, recognizes error patterns, and orchestrates repairs --
    all under governance control.

    Lifecycle:
        1. Create via get_autopoiesis_engine() (singleton).
        2. Register components with register_component().
        3. Call start() to begin the background monitoring loop.
        4. Call stop() during graceful shutdown.

    The engine is safe to use from any coroutine.  All internal state is
    protected by an asyncio.Lock so concurrent access is fine.
    """

    # -- Configuration constants --
    _TICK_INTERVAL: float = 10.0          # seconds between health checks
    _HEALTH_WINDOW: int = 30              # how many snapshots to keep per component
    _DEGRADATION_TICKS: int = 5           # consecutive declining ticks = degradation
    _CASCADE_WINDOW: float = 5.0          # seconds; errors within this window may be cascades
    _REPAIR_COOLDOWN: float = 60.0        # seconds before retrying repair on same component
    _MAX_REPAIR_HISTORY: int = 200        # bounded deque size
    _ESCALATION_THRESHOLD: int = 3        # failed repairs before escalating to next strategy
    _HUMAN_ESCALATION_THRESHOLD: int = 3  # failed escalation cycles before alerting human
    _ENERGY_MAX: float = 100.0            # full energy budget
    _ENERGY_PER_TICK: float = 0.5         # cost of each monitoring tick
    _ENERGY_RECOVERY_IDLE: float = 2.0    # energy recovered per idle-second
    _ENERGY_INTERACTION: float = 5.0      # energy gained from a successful interaction
    _ENERGY_LOW_THRESHOLD: float = 20.0   # below this, start shedding load
    _ENERGY_HIGH_THRESHOLD: float = 70.0  # above this, awaken optional subsystems
    _REPAIR_HANDLER_TIMEOUT: float = 30.0  # how long a caller waits for its repair receipt
    _PROBE_WORKERS = 4

    def __init__(self, *, tick_interval: float | None = None) -> None:
        # -- Component registry --
        self._health_fns: dict[str, HealthProbe] = {}
        self._probe_reads = SharedRead(capacity=self._PROBE_WORKERS, retention_s=0)
        self._probe_cursor = 0
        self._component_observations: dict[str, ComponentHealth] = {}
        #: For a component nothing monitors, what a repair of it is judged by, read before and after the repair only.
        self._repair_measures: dict[tuple[RepairStrategy, str], HealthProbe] = {}
        self._component_snapshots: dict[str, deque[ComponentSnapshot]] = defaultdict(
            lambda: deque(maxlen=self._HEALTH_WINDOW)
        )

        # -- Error tracking --
        self._fault_lock = checked_lock("autopoiesis.fault_history")
        self._error_buffer: deque[tuple[str, str, float]] = deque(maxlen=500)
        # (component, exception_type, timestamp)
        self._immune_memory: dict[str, ErrorSignature] = {}
        # fingerprint -> ErrorSignature

        # -- Cascade detection --
        self._recent_cascades: deque[_CascadeCluster] = deque(maxlen=50)

        # -- Repair tracking --
        self._repair_history: deque[RepairResult] = deque(maxlen=self._MAX_REPAIR_HISTORY)
        self._repair_bindings: dict[tuple[RepairStrategy, str], _RepairBinding] = {}
        self._repair_in_flight: _RepairInFlight | None = None
        self._last_repair_time: dict[str, float] = {}
        # component -> timestamp of last repair
        self._repair_attempts: dict[str, int] = defaultdict(int)
        # component -> consecutive failed repair count
        self._strategy_success: dict[RepairStrategy, list[bool]] = {
            s: [] for s in RepairStrategy
        }
        self._human_escalation_count: dict[str, int] = defaultdict(int)

        # -- Repair callbacks --
        # Subsystems register callables here so the engine can actually
        # restart / heal / isolate them.
        self._repair_handlers: dict[
            RepairStrategy, dict[str, Callable[[], Any]]
        ] = {s: {} for s in RepairStrategy}
        # Repairs asked for that no handler can run, each recorded once.
        self._repairs_with_no_handler: set[tuple[str, str]] = set()

        # -- Energy / metabolism --
        self._energy: float = self._ENERGY_MAX
        self._last_interaction_time: float = time.time()
        self._hibernated_components: set[str] = set()

        # -- Vitality --
        self._vitality: float | None = None
        self._vitality_valid_until: float | None = None

        # -- Background loop --
        self._tick_interval = tick_interval or self._TICK_INTERVAL
        self._task: asyncio.Task | None = None
        self._requested_tick: asyncio.Task | None = None
        self._next_tick_at = 0.0
        self._lock = asyncio.Lock()
        self._running = False

        logger.info(
            "AutopoiesisEngine created (tick_interval=%.1fs, window=%d)",
            self._tick_interval,
            self._HEALTH_WINDOW,
        )

    # ------------------------------------------------------------------
    # Component Registration
    # ------------------------------------------------------------------

    def register_component(
        self,
        name: str,
        health_fn: HealthProbe,
    ) -> None:
        """Register a subsystem so the engine can monitor its health.

        Args:
            name:      A unique, human-readable identifier (e.g. "memory_engine").
            health_fn: A cheap provider of a measured score or an unavailable observation.
        """
        if self._health_fns.get(name) is not health_fn:
            self._reset_repair_cooldown(name)
        self._health_fns[name] = health_fn
        self._component_observations[name] = ComponentHealth(None, "awaiting the first health observation")
        self._component_snapshots.pop(name, None)
        logger.info("Registered component for health monitoring: %s", name)

    def register_repair_handler(
        self,
        strategy: RepairStrategy,
        component: str,
        handler: Callable[[], Any],
        *,
        measure: HealthProbe | None = None,
    ) -> None:
        """Register a callable that performs a specific repair on a component.

        For example, a memory subsystem might register a CLEAR_CACHE handler
        that flushes its LRU cache, and a RESTART_COMPONENT handler that
        tears down and re-initializes its connection pool.

        Args:
            strategy:  Which repair strategy this handler implements.
            component: Which component this handler is for.
            handler:   An async or sync callable.  If async, it will be awaited.
            measure:   The action's independent health observation. It is read
                       around the action and during verification.
        """
        key = (strategy, component)
        changed = self.repair_handler(strategy, component) is not handler or self._repair_measures.get(key) is not measure
        self._repair_handlers[strategy][component] = handler
        if measure is None:
            self._repair_measures.pop(key, None)
        else:
            self._repair_measures[key] = measure
        if changed:
            self._reset_repair_cooldown(component, strategy)
        logger.debug(
            "Repair handler registered: %s / %s", strategy.value, component
        )

    def component_health_provider(self, name: str) -> HealthProbe | None:
        return self._health_fns.get(name)

    def remove_health_provider(self, name: str, *, expected: Callable[[], Any]) -> bool:
        """Remove one observer without affecting separately registered repairs."""
        if self._health_fns.get(name) is not expected:
            return False
        self._health_fns.pop(name)
        self._component_observations.pop(name, None)
        self._component_snapshots.pop(name, None)
        self._reset_repair_cooldown(name)
        return True

    def repair_handler(self, strategy: RepairStrategy, component: str) -> Callable[[], Any] | None:
        return self._repair_handlers[strategy].get(component)

    def remove_repair_handler(
        self, strategy: RepairStrategy, component: str, *, expected: Callable[[], Any],
    ) -> bool:
        if self.repair_handler(strategy, component) is not expected:
            return False
        self._repair_handlers[strategy].pop(component)
        self._repair_measures.pop((strategy, component), None)
        self._reset_repair_cooldown(component, strategy)
        return True

    def _reset_repair_cooldown(self, component: str, strategy: RepairStrategy | None = None) -> None:
        """Discard scheduling evidence for a repair binding that no longer exists."""
        for changed in RepairStrategy if strategy is None else (strategy,):
            key = (changed, component)
            if self.repair_handler(changed, component) is None:
                self._repair_bindings.pop(key, None)
            else:
                self._repair_bindings[key] = _RepairBinding()
        self._last_repair_time.pop(component, None)
        self._repair_attempts.pop(component, None)
        self._human_escalation_count.pop(component, None)

    def unregister_component(self, name: str) -> None:
        """Remove a component from monitoring.

        Safe to call even if the component was never registered.
        """
        provider = self.component_health_provider(name)
        if provider is not None:
            self.remove_health_provider(name, expected=provider)
        for strategy in RepairStrategy:
            handler = self.repair_handler(strategy, name)
            if handler is not None:
                self.remove_repair_handler(strategy, name, expected=handler)
        logger.info("Unregistered component: %s", name)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Begin the background health-monitoring loop.

        Safe to call multiple times; only the first call starts the loop.
        """
        if self._running:
            return
        self._running = True
        self._task = get_task_tracker().create_task(self._run_loop(), name="autopoiesis-loop")
        logger.info("Autopoiesis background loop STARTED")

    async def stop(self) -> None:
        """Stop the periodic driver and any pending on-demand tick."""
        self._running = False
        if self._task is not None:
            await cancel_and_join(self._task, owner="core.cognitive.autopoiesis")
            self._task = None
        if self._requested_tick is not None:
            await cancel_and_join(self._requested_tick, owner="core.cognitive.autopoiesis")
            self._requested_tick = None
        logger.info("Autopoiesis background loop STOPPED")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def tick(self) -> None:
        """Run one monitoring cycle manually.

        Useful for testing or when you want to force an immediate health check
        instead of waiting for the next scheduled tick.
        """
        await self._do_tick()

    def request_tick(self) -> asyncio.Task | None:
        """Schedule at most one due monitoring cycle and return immediately."""
        if self._requested_tick is not None and not self._requested_tick.done():
            return self._requested_tick
        if self._running or self._lock.locked() or time.monotonic() < self._next_tick_at:
            return None
        self._requested_tick = get_task_tracker().create_task(
            self._monitor_once(), name="autopoiesis-requested-tick", owner="core.cognitive.autopoiesis",
        )
        return self._requested_tick

    def get_vitality(self) -> float | None:
        """Return the last vitality measurement while its component evidence is current."""
        if self._vitality_valid_until is not None and time.monotonic() >= self._vitality_valid_until:
            return None
        return self._vitality

    def get_component_health(self, name: str) -> float | None:
        """Return the latest observed health score, or None while it is unavailable."""
        observation = self._component_observations.get(name)
        return observation.current().score if observation is not None else None

    def get_energy(self) -> float:
        """Return the current energy level (0.0 to ENERGY_MAX)."""
        return self._energy

    def record_error(self, component: str, exception_type: str) -> None:
        """Record that an error occurred in a component.

        This feeds the pattern-recognition system.  Call it from your error
        handlers so the autopoiesis engine can learn what breaks and when.

        Args:
            component:      Which subsystem had the error.
            exception_type: The name of the exception class (e.g. "ValueError").
        """
        self._record_local_error(component, exception_type)
        self._feed_adaptive_immunity(component, exception_type)

    def _record_local_error(self, component: str, exception_type: str) -> None:
        now = time.time()
        fp = ErrorSignature.make_fingerprint(exception_type, component)
        with self._fault_lock:
            self._error_buffer.append((component, exception_type, now))
            if fp in self._immune_memory:
                sig = self._immune_memory[fp]
                sig.last_seen = now
                sig.occurrence_count += 1
                sig.resolved = False
            else:
                self._immune_memory[fp] = ErrorSignature(
                    exception_type=exception_type,
                    component=component,
                    fingerprint=fp,
                    first_seen=now,
                    last_seen=now,
                    occurrence_count=1,
                )

    def _observed_fault(self, component: str, *, now: float) -> _FaultObservation | None:
        """Identify one current fault without guessing among co-occurring errors."""
        cutoff = now - self._tick_interval
        with self._fault_lock:
            seen = [event for event in self._error_buffer if event[0] == component and cutoff <= event[2] <= now]
            open_faults = {
                fingerprint for _, error, _ in seen
                if not self._immune_memory[fingerprint := ErrorSignature.make_fingerprint(error, component)].resolved
            }
            if len(open_faults) != 1:
                return None
            fingerprint, = open_faults
            return _FaultObservation(fingerprint, seen[-1], self._immune_memory[fingerprint].resolution_strategy)

    def _recent_faults(self, now: float, window_s: float) -> tuple[tuple[str, str, float], ...]:
        with self._fault_lock:
            return tuple(event for event in self._error_buffer if now - window_s <= event[2] <= now)

    @staticmethod
    def _feed_adaptive_immunity(component: str, exception_type: str) -> None:
        try:
            from core.container import ServiceContainer

            adaptive_immune = ServiceContainer.get("adaptive_immune_system", default=None)
            if adaptive_immune and hasattr(adaptive_immune, "observe_signature"):
                adaptive_immune.observe_signature(component, exception_type)
        except (ImportError, AttributeError, RuntimeError) as exc:
            _record_autopoiesis_degradation(
                exc,
                action="continued error tracking without adaptive immune signature feed",
                severity="warning",
                extra={"component": component, "exception_type": exception_type},
            )
            logger.debug("Adaptive immune signature feed skipped: %s", exc)

    def record_interaction_success(self) -> None:
        """Tell the engine that a user interaction completed successfully.

        This feeds energy back into the metabolism budget.  Healthy interactions
        are the system's "food" -- they prove it is functioning well and give
        it the resources to keep running.
        """
        self._energy = min(self._energy + self._ENERGY_INTERACTION, self._ENERGY_MAX)
        self._last_interaction_time = time.time()

    async def request_repair(
        self,
        component: str,
        strategy: RepairStrategy,
    ) -> RepairResult:
        """Request a specific repair action on a component.

        This is the public entry point for manually-triggered repairs.
        It still goes through governance -- the Will must approve it.

        Args:
            component: Which subsystem to repair.
            strategy:  Which repair strategy to use.

        Returns:
            A RepairResult describing what happened.
        """
        async with self._lock:
            return await self._execute_repair(component, strategy)

    def _did_not_help_lately(self, component: str, strategy: RepairStrategy) -> RepairResult | None:
        """The last run of this repair on this component, when it ran within the cooldown and did not help: asked for
        again inside the cooldown, that is the answer, and it is not run again. LIVE 21 November 2026, her immune system
        asked for reduce_load on global every few seconds while the host's memory was held by other programs, and it
        ran each time: "Repair INEFFECTIVE ... attempt #438" in 27 minutes."""
        binding = self._repair_bindings.get((strategy, component))
        result = binding.latest if binding is not None else None
        if (result is not None and result.governance_approved and not result.success
                and time.time() - result.timestamp < self._cooldown_of(component)):
            return result
        return None

    def _cooldown_of(self, component: str) -> float:
        """How long a repair on ``component`` waits before it may run again: the cooldown, doubled for each repair in a
        row that did not help, and never longer than the span her health is judged over. LIVE 22 November 2026
        reduce_load on global ran every two minutes, attempt #19, while other programs held the host's memory."""
        failures = self._repair_attempts.get(component, 0)
        longest = max(self._REPAIR_COOLDOWN, self._HEALTH_WINDOW * self._TICK_INTERVAL)
        doublings = max(0, failures - 1)
        saturation = math.ceil(math.log2(longest / self._REPAIR_COOLDOWN))
        return longest if doublings >= saturation else math.ldexp(self._REPAIR_COOLDOWN, doublings)

    async def _observe_repair_health(
        self, probe: HealthProbe | None,
        component: str, strategy: RepairStrategy, *, after: float | None = None,
    ) -> ComponentHealth | None:
        if probe is None:
            return None
        reading = await self._observe_component(component, probe, after=after)
        if isinstance(reading, ComponentHealth):
            now = time.monotonic()
            at = reading.sampled_at
            if at is not None and (at > now or (after is not None and at <= after)):
                return None
            current = reading.current(now=now)
            return current if current.score is not None else None
        _record_autopoiesis_degradation(
            reading,
            action="left the repair health observation unavailable",
            extra={"component": component, "strategy": strategy.value},
        )
        return None

    async def observe_recovery_health(self, repair: RepairResult) -> ComponentHealth | None:
        """Read an independent sample from the health owner bound to this repair."""
        key = (repair.strategy, repair.component)
        binding = self._repair_bindings.get(key)
        finished = repair.finished_at_monotonic
        before = repair.before_observation
        if (binding is None or binding.latest is not repair or finished is None
                or before is None or before.sampled_at is None):
            return None
        probe = self._repair_measures.get(key)
        if probe is None:
            probe = self._health_fns.get(repair.component)
        if probe is None:
            return None
        sample = await self._observe_component(repair.component, probe, after=finished)
        if self._repair_bindings.get(key) is not binding or binding.latest is not repair:
            return None
        if not isinstance(sample, ComponentHealth):
            _record_autopoiesis_degradation(sample, action="could not read independent repair health")
            return None
        now = time.monotonic()
        if (sample.sampled_at is None or not before.sampled_at <= finished < sample.sampled_at <= now
                or sample.measurement_source != before.measurement_source):
            return None
        reading = sample.current(now=now)
        return reading if reading.score is not None else None

    async def _observe_component(
        self, component: str, probe: HealthProbe, *, after: float | None = None,
        wait_s: float | None = None,
    ) -> ComponentHealth | Exception:
        async def sample() -> tuple[float, ComponentHealth | Exception]:
            return await _sample_health(probe)

        try:
            # One worker per registered probe, even after a caller stops waiting.
            started, reading = await self._probe_reads.read(
                (component, id(probe)), sample, wait_s=self._tick_interval if wait_s is None else wait_s,
                wait_for_slot=True,
            )
        except TimeoutError:
            return ComponentHealth(None, "the component health probe exceeded its monitoring interval")
        except SharedReadBusy:
            return ComponentHealth(None, "all component health probes still have active owners")
        except RuntimeError as exc:
            return exc
        if after is not None and started <= after:
            return ComponentHealth(None, "the probe began before the repair finished")
        return reading

    async def _read_registered_health(
        self, providers: dict[str, HealthProbe],
    ) -> dict[str, ComponentHealth | Exception]:
        """Pull from the registry with one round deadline and at most four waiters."""
        if not providers:
            return {}
        entries = deque(providers.items())
        start = self._probe_cursor % len(entries)
        entries.rotate(-start)
        readings: dict[str, ComponentHealth | Exception] = {}
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._tick_interval

        async def sample_until_deadline() -> None:
            while entries:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                name, probe = entries.popleft()
                readings[name] = await self._observe_component(name, probe, wait_s=remaining)

        await asyncio.gather(*(sample_until_deadline() for _ in range(min(len(entries), self._PROBE_WORKERS))))
        self._probe_cursor = (start + len(readings)) % len(providers)
        for name, _ in entries:
            readings[name] = ComponentHealth(None, "the monitoring interval ended before this probe could start")
        return readings

    def get_repair_history(self, limit: int = 50) -> list[RepairResult]:
        """Return the most recent repair results."""
        return list(self._repair_history)[-limit:]

    def get_immune_memory(self) -> dict[str, ErrorSignature]:
        """Return the full immune memory (all error signatures ever seen)."""
        with self._fault_lock:
            return {name: replace(signature) for name, signature in self._immune_memory.items()}

    def get_status(self) -> dict[str, Any]:
        """Return a comprehensive status snapshot for dashboards or logging."""
        now = time.monotonic()
        observations = {
            name: observation.current(now=now)
            for name, observation in self._component_observations.copy().items()
        }
        observed = sum(observation.score is not None for observation in observations.values())
        vitality = self.get_vitality()
        flight = self._repair_in_flight
        return {
            "vitality": round(vitality, 3) if observed and vitality is not None else None,
            "energy": round(self._energy, 1),
            "components": {
                name: round(observation.score, 3) if observation.score is not None else None
                for name, observation in observations.items()
            },
            "component_health_coverage": {"observed": observed, "registered": len(observations)},
            "component_health_gaps": {
                name: observation.reason for name, observation in observations.items() if observation.score is None
            },
            "component_health_observations": {
                name: {
                    "reason": observation.reason,
                    "age_s": round(now - observation.sampled_at, 3) if observation.sampled_at is not None else None,
                    **({"source": observation.measurement_source} if observation.measurement_source else {}),
                }
                for name, observation in observations.items()
            },
            "hibernated": sorted(self._hibernated_components),
            "immune_memory_size": len(self._immune_memory),
            "repair_history_size": len(self._repair_history),
            "repair_in_progress": (
                {"component": flight.component, "strategy": flight.strategy.value}
                if flight is not None and not flight.task.done() else None
            ),
            "recent_cascades": len(self._recent_cascades),
            "running": self._running,
            "strategy_success_rates": {
                s.value: self._strategy_success_rate(s)
                for s in RepairStrategy
            },
        }

    # ------------------------------------------------------------------
    # Background loop
    # ------------------------------------------------------------------

    async def _run_loop(self) -> None:
        """The background loop.  Runs until stop() is called."""
        logger.debug("Autopoiesis loop entered")
        if self._requested_tick is not None and not self._requested_tick.done():
            await asyncio.shield(self._requested_tick)
        while self._running:
            await asyncio.sleep(max(0.0, self._next_tick_at - time.monotonic()))
            if self._running:
                await self._monitor_once()

    async def _monitor_once(self) -> None:
        previous = self._vitality
        try:
            await self.tick()
            vitality = self._vitality
            if vitality is not None and vitality < 0.3 and (previous is None or previous >= 0.3):
                logger.warning("Autopoiesis: vitality critically low (%.2f) after a repair cycle.", vitality)
        except _AUTOPOIESIS_RECOVERABLE_ERRORS as exc:
            self._vitality = None
            _record_autopoiesis_degradation(
                exc,
                action="left vitality unavailable and kept monitoring available for another cycle",
                severity="degraded",
            )
            logger.exception("Autopoiesis monitoring cycle failed")
        finally:
            self._next_tick_at = time.monotonic() + self._tick_interval

    async def _do_tick(self) -> None:
        """One full monitoring cycle."""
        async with self._lock:
            # 1. Collect health snapshots. Each health function reads another organ under that organ's own lock, so
            # they run on a thread: LIVE 11 November 2026, lockdep measured this tick holding her event loop 19.6 s in
            # adaptive immunity's status and 2.7 s loading the capability catalog.
            providers = self._health_fns.copy()
            readings = await self._read_registered_health(providers)
            snapshots = self._collect_snapshots(readings, providers=providers)

            # 2. Spend energy for this tick.
            self._energy = max(0.0, self._energy - self._ENERGY_PER_TICK)

            # 3. Recover energy proportional to idle time.
            self._recover_energy()

            # 4. Detect degradation and trigger repairs.
            degraded = self._detect_degradation(snapshots)
            self._detect_cascades()

            # 5. For each degraded component, attempt repair.
            for component in degraded:
                strategy = self._choose_strategy(component)
                if strategy is not None:
                    await self._execute_repair(component, strategy)

            # 6. Manage metabolism (hibernate / awaken).
            self._manage_metabolism()

            # 7. Recompute vitality.
            self._recompute_vitality()

        logger.debug(
            "Autopoiesis tick complete: vitality=%s energy=%.1f components=%d",
            self._vitality,
            self._energy,
            len(self._health_fns),
        )

    # ------------------------------------------------------------------
    # 1. Health collection
    # ------------------------------------------------------------------

    def _collect_snapshots(
        self,
        readings: dict[str, Any] | None = None,
        *,
        providers: dict[str, HealthProbe] | None = None,
    ) -> dict[str, ComponentSnapshot]:
        """Store a health snapshot of every registered component, from ``readings`` when given."""
        now = time.time()
        snapshots: dict[str, ComponentSnapshot] = {}
        if readings is None:
            providers = self._health_fns.copy()
            readings = {name: _read_sync_health(probe) for name, probe in providers.items()}
        error_counts = Counter(component for component, _, _ in self._recent_faults(now, self._tick_interval))

        for name in readings:
            provider = self._health_fns.get(name)
            if provider is None:
                continue
            if providers is not None and providers.get(name) is not provider:
                continue
            try:
                raw = readings.get(name)
                if isinstance(raw, Exception):
                    raise raw
                observation = _health_observation(raw)
            except (*_AUTOPOIESIS_RECOVERABLE_ERRORS, StopIteration) as exc:
                _record_autopoiesis_degradation(
                    exc,
                    action="recorded an unavailable health observation",
                    severity="warning",
                    extra={"component": name},
                )
                observation = ComponentHealth(None, f"health provider raised {type(exc).__name__}")
            observation = observation.current()
            previous = self._component_observations.get(name)
            if (
                previous is not None and previous.sampled_at is not None and observation.sampled_at is not None
                and observation.sampled_at < previous.sampled_at
            ):
                continue
            self._component_observations[name] = observation
            health = observation.score
            if health is None:
                self._component_snapshots.pop(name, None)
                continue
            history = self._component_snapshots[name]
            if (observation.sampled_at is not None and history and history[-1].sampled_at is not None
                    and observation.sampled_at <= history[-1].sampled_at):
                continue

            snap = ComponentSnapshot(
                component=name,
                health=health,
                error_count=error_counts[name],
                timestamp=now,
                sampled_at=observation.sampled_at,
            )
            history.append(snap)
            snapshots[name] = snap

        return snapshots

    # ------------------------------------------------------------------
    # 2. Degradation detection
    # ------------------------------------------------------------------

    def _detect_degradation(
        self, current_snapshots: dict[str, ComponentSnapshot]
    ) -> list[str]:
        """Find components whose health has been declining for N consecutive ticks.

        A component is "degrading" if each of the last N snapshots has a lower
        health score than the one before it.  This filters out momentary dips
        and only flags sustained declines.

        Returns a list of component names that are currently degrading.
        """
        degraded: list[str] = []

        for name in current_snapshots:
            history = self._component_snapshots[name]
            if len(history) < self._DEGRADATION_TICKS:
                continue  # not enough data yet

            # Look at the most recent N snapshots.
            recent = list(history)[-self._DEGRADATION_TICKS:]
            is_declining = all(
                recent[i].health > recent[i + 1].health
                for i in range(len(recent) - 1)
            )

            if is_declining:
                latest = recent[-1].health
                logger.warning(
                    "Degradation detected: %s declining over %d ticks (now %.3f)",
                    name,
                    self._DEGRADATION_TICKS,
                    latest,
                )
                degraded.append(name)

            # Also flag components that are critically low regardless of trend.
            elif name in current_snapshots and current_snapshots[name].health < 0.2:
                logger.warning(
                    "Critical health: %s at %.3f", name, current_snapshots[name].health
                )
                degraded.append(name)

        return degraded

    # ------------------------------------------------------------------
    # 3. Pattern recognition
    # ------------------------------------------------------------------

    def _detect_cascades(self) -> list[_CascadeCluster]:
        """Report fault clusters. Their order gives a starting point for diagnosis."""
        recent_errors = list(self._recent_faults(time.time(), self._tick_interval))

        if len(recent_errors) < 2:
            return []

        # Sort by timestamp.
        recent_errors.sort(key=lambda x: x[2])

        clusters: list[_CascadeCluster] = []
        used: set[int] = set()

        for i, (comp_a, exc_a, ts_a) in enumerate(recent_errors):
            if i in used:
                continue

            cluster_members: list[tuple[str, str, float]] = []
            for j, (comp_b, exc_b, ts_b) in enumerate(recent_errors):
                if j == i or j in used:
                    continue
                if comp_b != comp_a and abs(ts_b - ts_a) <= self._CASCADE_WINDOW:
                    cluster_members.append((comp_b, exc_b, ts_b))
                    used.add(j)

            if cluster_members:
                used.add(i)
                cluster = _CascadeCluster(
                    root_component=comp_a,
                    affected_components={m[0] for m in cluster_members},
                    error_signatures=[
                        ErrorSignature.make_fingerprint(exc_a, comp_a)
                    ] + [
                        ErrorSignature.make_fingerprint(m[1], m[0])
                        for m in cluster_members
                    ],
                )
                clusters.append(cluster)
                logger.warning(
                    "Fault cluster: first reported by %s, also reported by %s",
                    comp_a,
                    sorted(cluster.affected_components),
                )

        # Store for external inspection.
        for c in clusters:
            self._recent_cascades.append(c)

        return clusters

    def _get_recurring_signatures(self, min_occurrences: int = 3) -> list[ErrorSignature]:
        """Return error signatures that keep happening.

        These are the "known diseases" of the system.  A recurring signature
        means the same kind of error keeps showing up in the same component.

        Args:
            min_occurrences: How many times an error must appear before it
                             counts as recurring.
        """
        return [
            sig for sig in self.get_immune_memory().values()
            if sig.occurrence_count >= min_occurrences and not sig.resolved
        ]

    # ------------------------------------------------------------------
    # 4. Strategy selection
    # ------------------------------------------------------------------

    def _choose_strategy(self, component: str) -> RepairStrategy | None:
        """Pick the best repair strategy for a degraded component.

        The engine starts with the gentlest strategy (HEAL) and escalates
        through the list each time a strategy fails.  If a strategy has
        worked for this component's error signature before (stored in immune
        memory), it skips straight to that strategy.

        Returns None if the component is in cooldown or has exhausted all
        strategies.
        """
        now = time.time()

        # Cooldown check: don't spam repairs.
        last_repair = self._last_repair_time.get(component, 0.0)
        if now - last_repair < self._cooldown_of(component):
            return None

        attempts = self._repair_attempts.get(component, 0)
        if not attempts and (fault := self._observed_fault(component, now=now)) is not None:
            if fault.prior_strategy is not None:
                binding = self._repair_bindings.get((fault.prior_strategy, component))
                if binding is not None and fault.fingerprint in binding.recovered_signatures:
                    return fault.prior_strategy

        # Failed attempts need access to other strategies despite past successes.
        escalation_index = attempts // self._ESCALATION_THRESHOLD

        # The gentlest strategy left that this component has a handler for. A
        # strategy with no handler cannot work, so trying it is not a repair:
        # LIVE, day run 4 (9 November 2026), reduce_load/global had none, was
        # tried 202 times in 35 minutes, each a recorded failure, and her
        # resilience took every one as a new loss (depletion 0.42 to 0.63 in 25
        # minutes, frustration 1.00).
        for strategy in _ESCALATION_ORDER[escalation_index:]:
            if self._repair_handlers.get(strategy, {}).get(component) is not None:
                return strategy

        # All strategies this component can be repaired by are exhausted, or it
        # has none.  Flag for human escalation (which throttles itself).
        self._escalate_to_human(component)
        return None

    # ------------------------------------------------------------------
    # 5. Repair execution
    # ------------------------------------------------------------------

    async def _execute_repair(
        self, component: str, strategy: RepairStrategy,
    ) -> RepairResult:
        """Wait for one owned repair without cancelling an effect already underway."""
        flight = self._repair_in_flight
        binding = self._repair_bindings.get((strategy, component))
        if flight is not None:
            if not flight.task.done():
                return self._pending_repair(component, strategy, flight)
            self._repair_in_flight = None
            if (flight.component == component and flight.strategy is strategy
                    and flight.binding is binding and not flight.task.cancelled()):
                return flight.task.result()

        if self._did_not_help_lately(component, strategy) is not None:
            return RepairResult(
                component, strategy, False, None, None, governance_approved=False,
                error_message="This repair is waiting for its cooldown after the previous attempt.",
                disposition=RepairDisposition.COOLDOWN,
            )
        if binding is None:
            return await self._perform_repair(component, strategy, expected=None)
        task = get_task_tracker().create_task(
            self._perform_repair(component, strategy, expected=binding),
            name=f"autopoiesis-repair:{component}", owner="core.cognitive.autopoiesis",
        )
        flight = self._repair_in_flight = _RepairInFlight(component, strategy, binding, task)
        try:
            result = await asyncio.wait_for(asyncio.shield(task), timeout=self._REPAIR_HANDLER_TIMEOUT)
        except TimeoutError:
            if not task.done():
                return self._pending_repair(component, strategy, flight)
            result = task.result()
        self._repair_in_flight = None
        return result

    @staticmethod
    def _pending_repair(component: str, strategy: RepairStrategy, flight: _RepairInFlight) -> RepairResult:
        return RepairResult(
            component, strategy, False, None, None, governance_approved=False,
            error_message=f"The repair for {flight.component} is still running and has no measured outcome yet.",
            disposition=RepairDisposition.IN_PROGRESS, evidence_unavailable=True,
        )

    async def _perform_repair(
        self,
        component: str,
        strategy: RepairStrategy,
        *,
        expected: _RepairBinding | None,
    ) -> RepairResult:
        """Execute a repair action, gated by governance.

        Steps:
            1. Record health before repair.
            2. Ask the Unified Will for permission.
            3. If approved, run the registered repair handler.
            4. Record health after repair.
            5. Log the result and update success tracking.
        """
        key = (strategy, component)
        if self._repair_bindings.get(key) is not expected:
            return RepairResult(
                component, strategy, False, None, None, governance_approved=False,
                error_message="The repair owner changed before execution.",
                disposition=RepairDisposition.SUPERSEDED,
            )
        component_probe = self._health_fns.get(component)
        repair_probe = self._repair_measures.get(key)
        probe = component_probe if repair_probe is None else repair_probe
        health_before = self.get_component_health(component) if repair_probe is None else None

        t0 = time.time()

        # -- Nothing to run --
        # A repair nobody registered a handler for is not attempted and not put
        # to the Will. It is a gap in what can be repaired, recorded once per
        # (strategy, component); counted as a fresh failure each time, it was a
        # loss her resilience took every few seconds. LIVE, day run 4 (9 November
        # 2026): the adaptive immune system asked for reduce_load/global through
        # request_repair 188 times in 37 minutes, and her depletion rose to 0.61.
        handler = self._repair_handlers[strategy].get(component)
        if handler is None:
            gap = (strategy.value, component)
            if gap not in self._repairs_with_no_handler:
                self._repairs_with_no_handler.add(gap)
                _record_autopoiesis_degradation(
                    RuntimeError(f"No repair handler registered for {strategy.value}/{component}"),
                    action="recorded once: no handler is registered for this repair, so it is not attempted",
                    severity="warning",
                    extra={"component": component, "strategy": strategy.value},
                )
            return RepairResult(
                component=component,
                strategy=strategy,
                success=False,
                health_before=health_before,
                health_after=health_before,
                governance_approved=False,
                error_message=f"No repair handler registered for {strategy.value}/{component}",
                duration_ms=0.0,
                disposition=RepairDisposition.UNAVAILABLE,
            )

        binding = self._repair_bindings[key]

        def binding_is_current() -> bool:
            return self._repair_bindings.get(key) is binding

        # -- Governance gate --
        approved = await asyncio.to_thread(self._request_governance_approval, component, strategy)
        if not binding_is_current():
            return RepairResult(
                component=component,
                strategy=strategy,
                success=False,
                health_before=health_before,
                health_after=None,
                governance_approved=approved,
                error_message="the repair binding changed during authorization",
                disposition=RepairDisposition.SUPERSEDED,
            )
        if not approved:
            result = RepairResult(
                component=component,
                strategy=strategy,
                success=False,
                health_before=health_before,
                health_after=health_before,
                governance_approved=False,
                error_message="Repair denied by governance (Will did not approve)",
                duration_ms=0.0,
                disposition=RepairDisposition.DENIED,
            )
            self._repair_history.append(result)
            binding.latest = result
            logger.info(
                "Repair DENIED by governance: %s / %s", strategy.value, component
            )
            return result

        before_observation = await self._observe_repair_health(probe, component, strategy)
        health_before = before_observation.score if before_observation is not None else None

        if not binding_is_current():
            return RepairResult(
                component=component,
                strategy=strategy,
                success=False,
                health_before=health_before,
                health_after=None,
                error_message="the repair binding changed before execution",
                disposition=RepairDisposition.SUPERSEDED,
            )

        # -- Execute the handler --
        fault = self._observed_fault(component, now=time.time())
        error_msg = ""
        execution: bool | RecoveryEffect = False
        try:
            logger.info(
                "Executing repair: %s on %s (health_before=%s)",
                strategy.value,
                component,
                health_before,
            )
            execution = await self._run_repair_handler(handler)
        except _AUTOPOIESIS_RECOVERABLE_ERRORS as exc:
            _record_autopoiesis_degradation(
                exc,
                action="repair handler failed; recorded failure and escalated future strategy",
                severity="degraded",
                extra={"component": component, "strategy": strategy.value},
            )
            exception_type = type(exc).__name__
            if binding_is_current():
                self._record_local_error(component, exception_type)
                await asyncio.to_thread(self._feed_adaptive_immunity, component, exception_type)
            error_msg = f"{type(exc).__name__}: {exc}"
            logger.error("Repair handler failed: %s / %s -- %s", strategy.value, component, error_msg)

        handler_completed_at = time.monotonic()
        effect = execution if isinstance(execution, RecoveryEffect) else None
        disposition = effect.disposition if effect is not None else RepairDisposition.EXECUTED
        after_observation = (
            await self._observe_repair_health(probe, component, strategy, after=handler_completed_at)
            if binding_is_current() and disposition is RepairDisposition.EXECUTED else None
        )
        health_after = after_observation.score if after_observation is not None else None
        if (before_observation is not None and after_observation is not None
                and before_observation.measurement_source != after_observation.measurement_source):
            health_after = None
        binding_current = binding_is_current()
        if not binding_current:
            health_after = None
            if not error_msg:
                error_msg = "the health provider changed during the repair"

        duration_ms = (time.time() - t0) * 1000

        # Did the repair actually help?
        delta = health_after - health_before if health_before is not None and health_after is not None else None
        comparable = delta is not None
        improved = delta is not None and delta > 0.0
        success = effect.improved if effect is not None else execution is True
        effective = binding_current and success and (effect is not None or improved)
        evidence_unavailable = (
            not binding_current
            or (effect.change is None if effect is not None else success and not comparable)
        )

        result = RepairResult(
            component=component,
            strategy=strategy,
            success=effective,
            health_before=health_before,
            health_after=health_after,
            governance_approved=True,
            error_message=error_msg or (
                effect.detail if effect is not None and not effect.improved else
                "repair effect could not be measured" if effect is None and not comparable else ""
            ),
            duration_ms=duration_ms,
            effect=effect,
            finished_at_monotonic=handler_completed_at,
            before_observation=before_observation,
            disposition=disposition if binding_current else RepairDisposition.SUPERSEDED,
            evidence_unavailable=evidence_unavailable,
        )
        self._repair_history.append(result)
        if not binding_current:
            logger.info("Repair binding changed: %s on %s", strategy.value, component)
            return result
        binding.latest = result
        self._last_repair_time[component] = result.timestamp

        if disposition is not RepairDisposition.EXECUTED:
            logger.info("Repair %s: %s on %s (%s)", disposition.value, strategy.value, component, result.error_message)
            return result

        if effect is not None and effect.change is None:
            logger.info("Repair outcome unavailable: %s on %s (%s)", strategy.value, component, result.error_message)
            return result

        if effect is None and success and not comparable:
            logger.info("Repair %s on %s finished without comparable health observations", strategy.value, component)
            return result

        # Update strategy success tracking.
        successes = self._strategy_success[strategy]
        successes.append(effective)
        if len(successes) > 100:
            # Keep only the most recent 100 outcomes.
            self._strategy_success[strategy] = successes[-100:]

        # Update repair attempt counter.
        if effective:
            self._repair_attempts[component] = 0
            if effect is not None:
                logger.info("Repair measured progress: %s on %s (%s %s, %s)",
                            strategy.value, component, effect.change, effect.unit, effect.target)
            else:
                if fault is not None:
                    self._record_fault_recovery(component, strategy, fault, binding)
                logger.info("Repair SUCCEEDED: %s on %s (%.3f -> %.3f, +%.3f)",
                            strategy.value, component, health_before, health_after, result.health_delta)
        else:
            self._repair_attempts[component] = self._repair_attempts.get(component, 0) + 1
            # The first that did not help is news; the same again, waited longer for each time, is what she already knows.
            (logger.warning if self._repair_attempts[component] == 1 else logger.info)(
                "Repair INEFFECTIVE: %s on %s (%s), attempt #%d",
                strategy.value,
                component,
                effect.detail if effect is not None else f"{health_before} -> {health_after}",
                self._repair_attempts[component],
            )

        return result

    async def _run_repair_handler(self, handler: Callable[[], Any]) -> bool | RecoveryEffect:
        ret = handler() if inspect.iscoroutinefunction(handler) else await asyncio.to_thread(handler)
        if inspect.isawaitable(ret):
            ret = await ret
        return ret if isinstance(ret, RecoveryEffect) else ret is None or bool(ret)

    def _request_governance_approval(
        self, component: str, strategy: RepairStrategy
    ) -> bool:
        """Ask the Unified Will whether this repair is authorized.

        The Will evaluates the repair as a STATE_MUTATION action.  If the Will
        is not available, repairs fail closed. Autopoiesis may diagnose and
        queue future attempts, but it does not mutate runtime state without a
        positive Will decision.
        """
        try:
            from core.governance.recovery_authority import (
                build_internal_recovery_context,
            )
            from core.will import ActionDomain, get_will

            will = get_will()
            recovery_context = build_internal_recovery_context(
                "autopoiesis_engine",
                strategy.value,
                evidence={
                    "component": component,
                    "strategy": strategy.value,
                    "health": self.get_component_health(component),
                    "repair_attempts": self._repair_attempts.get(component, 0),
                },
            )
            decision = will.decide(
                content=f"Autopoiesis repair: {strategy.value} on {component}",
                source="autopoiesis_engine",
                domain=ActionDomain.STATE_MUTATION,
                priority=0.7,
                context=recovery_context,
            )
            return decision.is_approved()
        except (ImportError, AttributeError, RuntimeError) as exc:
            _record_autopoiesis_degradation(
                exc,
                action="denied repair because Unified Will was unavailable",
                severity="critical",
                extra={"component": component, "strategy": strategy.value},
            )
            logger.debug(
                "Governance unavailable (%s), denying repair by default", exc
            )
            return False

    def _record_fault_recovery(
        self, component: str, strategy: RepairStrategy, fault: _FaultObservation, binding: _RepairBinding,
    ) -> None:
        """Keep the observed recovery only for the exact fault seen before the action."""
        with self._fault_lock:
            latest = next((event for event in reversed(self._error_buffer) if event[0] == component), None)
            if latest is not fault.latest_occurrence:
                return
            signature = self._immune_memory[fault.fingerprint]
            signature.resolved = True
            signature.resolution_strategy = strategy
            binding.recovered_signatures.add(fault.fingerprint)
        logger.info("Immune memory updated: %s recovered after %s", fault.fingerprint, strategy.value)

    def _escalate_to_human(self, component: str) -> None:
        """All automated repair strategies have been exhausted.  Alert the operator.

        This is the last resort.  The engine has tried every strategy it knows
        and none of them worked.  A human needs to look at this.
        """
        self._human_escalation_count[component] += 1
        count = self._human_escalation_count[component]

        if count <= self._HUMAN_ESCALATION_THRESHOLD:
            tried = [s.value for s in _ESCALATION_ORDER if self._repair_handlers.get(s, {}).get(component) is not None]
            logger.critical(  # one with no repair registered said it had "exhausted" them (10 November 2026)
                "HUMAN ESCALATION REQUIRED: component '%s' %s (%d/%d escalations). Manual intervention needed.",
                component, f"has exhausted the repairs registered for it ({', '.join(tried)})" if tried
                else "has no automated repair registered for it", count, self._HUMAN_ESCALATION_THRESHOLD)
        else:
            # After too many escalations, stop flooding logs -- just warn periodically.
            if count % 10 == 0:
                logger.warning(
                    "Component '%s' still unresolved after %d human escalations",
                    component,
                    count,
                )

    # ------------------------------------------------------------------
    # 6. Metabolism
    # ------------------------------------------------------------------

    def _recover_energy(self) -> None:
        """Recover energy proportional to how long the system has been idle.

        Idle time means no user interactions.  The longer the system sits
        quietly, the more energy it recovers -- like sleeping.
        """
        now = time.time()
        idle_seconds = now - self._last_interaction_time
        # Diminishing returns: most recovery happens in the first few minutes.
        # After 5 minutes of idle, recovery rate plateaus.
        effective_idle = min(idle_seconds, 300.0)
        recovery = (effective_idle / 300.0) * self._ENERGY_RECOVERY_IDLE
        self._energy = min(self._energy + recovery, self._ENERGY_MAX)

    def _manage_metabolism(self) -> None:
        """Hibernate or awaken subsystems based on current energy level.

        When energy drops below the low threshold, non-essential components
        are "hibernated" -- they stop receiving ticks and their background
        work is paused.  When energy climbs back above the high threshold,
        they are awakened.

        A component is considered "essential" if its health function is
        registered.  Hibernation does not unregister a component; it just
        marks it as sleeping so external callers can check and skip it.
        """
        if self._energy < self._ENERGY_LOW_THRESHOLD:
            # Shed load: hibernate components that are already healthy.
            # We keep the sick ones monitored so we can try to heal them.
            for name in list(self._health_fns):
                if name in self._hibernated_components:
                    continue
                health = self.get_component_health(name)
                if health is not None and health > 0.8:
                    # Healthy component -- safe to sleep.
                    self._hibernated_components.add(name)
                    logger.info(
                        "Metabolism: hibernating '%s' (energy=%.1f, health=%.3f)",
                        name,
                        self._energy,
                        health,
                    )
        elif self._energy > self._ENERGY_HIGH_THRESHOLD:
            # Awaken everything.
            if self._hibernated_components:
                awakened = sorted(self._hibernated_components)
                self._hibernated_components.clear()
                logger.info(
                    "Metabolism: awakening %d components (energy=%.1f): %s",
                    len(awakened),
                    self._energy,
                    awakened,
                )

    def is_hibernated(self, component: str) -> bool:
        """Check whether a component is currently hibernated to save energy."""
        return component in self._hibernated_components

    # ------------------------------------------------------------------
    # 7. Vitality computation
    # ------------------------------------------------------------------

    def _recompute_vitality(self) -> None:
        """Recompute the system-wide vitality index.

        Vitality is a single number (0.0 to 1.0) that answers the question:
        "How healthy is the system right now?"

        It is computed as a weighted combination of:
            - Average component health (60% weight)
            - Energy level as a fraction of max (20% weight)
            - Recent repair success rate (20% weight)

        Vitality requires at least one measured component.
        """
        # Average component health.
        now = time.monotonic()
        healths = []
        expiries = []
        independent: dict[tuple[bool, str], ComponentHealth] = {}
        for name, observation in self._component_observations.copy().items():
            key = (True, observation.measurement_source) if observation.measurement_source else (False, name)
            existing = independent.get(key)
            if existing is None or (observation.sampled_at or 0.) > (existing.sampled_at or 0.):
                independent[key] = observation
        for observation in independent.values():
            score = observation.current(now=now).score
            if score is not None:
                healths.append(score)
                if observation.valid_until is not None:
                    expiries.append(observation.valid_until)
        self._vitality_valid_until = min(expiries, default=None)
        if not healths:
            self._vitality = None
            return
        avg_health = sum(healths) / len(healths)

        # Energy fraction.
        energy_fraction = self._energy / self._ENERGY_MAX

        # Recent repair success rate (across all strategies).
        all_outcomes: list[bool] = []
        for outcomes in self._strategy_success.values():
            all_outcomes.extend(outcomes[-20:])  # last 20 per strategy
        if all_outcomes:
            repair_rate = sum(all_outcomes) / len(all_outcomes)
        else:
            # No repairs attempted yet -- that is a good sign.
            repair_rate = 1.0

        self._vitality = (
            0.6 * avg_health
            + 0.2 * energy_fraction
            + 0.2 * repair_rate
        )
        self._vitality = max(0.0, min(1.0, self._vitality))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _strategy_success_rate(self, strategy: RepairStrategy) -> float | None:
        """Return the success rate for a given strategy, or None if never tried."""
        outcomes = self._strategy_success[strategy]
        if not outcomes:
            return None
        return round(sum(outcomes) / len(outcomes), 3)

    def _error_rate(self, component: str, window_seconds: float = 60.0) -> float:
        """Compute the error rate (errors per minute) for a component."""
        count = sum(1 for comp, _, _ in self._recent_faults(time.time(), window_seconds) if comp == component)
        minutes = window_seconds / 60.0
        return count / minutes if minutes > 0 else 0.0


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_engine_instance: AutopoiesisEngine | None = None

def get_autopoiesis_engine() -> AutopoiesisEngine:
    """Return the singleton AutopoiesisEngine instance.

    Creates the engine on first call.  This function is safe to call from
    anywhere -- it does not start the background loop (call start() for that).
    """
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = AutopoiesisEngine()
    return _engine_instance
