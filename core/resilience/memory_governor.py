import asyncio
import gc
import logging
import math
import os
import sqlite3
import sys
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

from core.resilience.runaway_budget import RunawayPolicy, RunawayVerdict, get_runaway_budget
from core.runtime import resource_psutil as psutil
from core.runtime.errors import record_degradation
from core.runtime.lockdep import checked_async_lock
from core.runtime.resource_observation import get_resource_observer
from core.runtime.service_access import resolve_inference_gate
from core.utils.exceptions import capture_and_log
from core.utils.memory_monitor import get_memory_pressure_snapshot, process_memory_bytes
from core.utils.task_tracker import get_task_tracker

logger = logging.getLogger("Aura.Resilience.MemoryGovernor")


def _mlx_registry_snapshot(module) -> dict:
    """The MLX client registry as an atomic dict, or {} when unavailable."""
    if module is None:
        return {}
    snapshot = getattr(module, "clients_snapshot", None)
    if callable(snapshot):
        try:
            return dict(snapshot())
        except (RuntimeError, TypeError, ValueError):
            return {}
    return {}


_PROCESS_INSPECTION_ERRORS = (
    psutil.NoSuchProcess,
    psutil.AccessDenied,
    psutil.ZombieProcess,
)
_MODEL_UNLOAD_ERRORS = (
    AttributeError,
    ConnectionError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
)
_RSS_SAMPLE_ERRORS = (
    AttributeError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
) + _PROCESS_INSPECTION_ERRORS
_PROCESS_TERMINATION_ERRORS = _PROCESS_INSPECTION_ERRORS + (OSError,)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)) or default)
    except (TypeError, ValueError, OverflowError):
        return float(default)


@dataclass(frozen=True, slots=True)
class ProcessMemorySample:
    core_mb: float | None
    children_mb: float | None
    measured_lower_bound_mb: float
    worker_pids: frozenset[int] | None = None

    @property
    def complete(self) -> bool:
        return self.core_mb is not None and self.children_mb is not None


class MemoryGovernor:
    """Monitors system memory and enforces pruning/unloading thresholds.
    
    Daily-use thresholds are ordered rungs of the same host-derived envelope
    used by worker admission and the external watchdog.
    """
    def __init__(self, orchestrator: Any):
        self.orchestrator = orchestrator
        self.is_running = False
        self._task: asyncio.Task | None = None
        self._policy_lane = checked_async_lock("resilience.memory_governor.policy")
        self._proc = psutil.Process(os.getpid())

        # Thresholds in MB. These intentionally sit below the out-of-band
        # MemoryWatchdog hard/lethal ladder so graceful cleanup runs first.
        try:
            total_mb = psutil.virtual_memory().total / (1024 * 1024)
        except _RSS_SAMPLE_ERRORS:
            total_mb = 65536.0
        try:
            from core.runtime.desktop_boot_safety import compute_desktop_memory_envelope

            envelope = compute_desktop_memory_envelope(int(total_mb * 1024 * 1024))
            prune_default = envelope.governor_prune_mb
            unload_default = envelope.governor_unload_mb
            critical_default = envelope.governor_critical_mb
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
            prune_default = min(28672.0, total_mb * 0.44)
            unload_default = min(34816.0, total_mb * 0.53)
            critical_default = min(40960.0, total_mb * 0.62)
        self.threshold_prune = int(_env_float("AURA_GOVERNOR_PRUNE_MB", prune_default))
        self.threshold_unload = int(_env_float("AURA_GOVERNOR_UNLOAD_MB", unload_default))
        self.threshold_critical = int(_env_float("AURA_GOVERNOR_CRITICAL_MB", critical_default))

        self.check_interval = 60.0  # Seconds
        self._last_vacuum_time = time.monotonic()
        self._last_vector_prune_time = time.monotonic()
        self.vector_prune_interval_s = 86400.0
        self.prune_cooldown_s = 120.0
        self.unload_cooldown_s = 180.0
        self.critical_cooldown_s = 60.0
        self.prune_hysteresis_mb = 1024.0
        self.unload_hysteresis_mb = 2048.0
        self._last_prune_action_time = 0.0
        self._last_unload_action_time = 0.0
        self._last_critical_action_time = 0.0
        self._last_prune_rss_mb = 0.0
        self._last_unload_rss_mb = 0.0
        self._loop_failure_count = 0
        self._last_policy_sample: dict[str, Any] = {}
        self._last_forecast_reclaim: dict[str, Any] = {}
        self._cleanup_events: list[dict[str, Any]] = []
        self._model_resource_state = "boot"
        self._model_allocation_identity: tuple[tuple[Any, ...], ...] = ()
        #: The model workers in her process tree at the last sample, by pid, whether or not her client registry holds
        #: them: a worker that came or went is a load or an unload, which the trend is not to read as growth.
        self._sampled_worker_pids: frozenset[int] = frozenset()
        self._model_settle_until = 0.0
        self._model_settling_s = max(
            0.0, _env_float("AURA_RUNAWAY_MODEL_SETTLING_S", 180.0)
        )
        self._trend_provisional = True
        self._trend_has_gap = False

        # Watches the RSS *trend* and whether our own cleanup is achieving
        # anything. The thresholds above answer "how bad is it now"; this
        # answers "is it getting worse and is anything I do about it helping" —
        # the judgement a receipt-only system structurally cannot make.
        self._runaway = get_runaway_budget().detector(
            "managed_rss_mb", RunawayPolicy.for_memory_mb(sample_valid_for_s=2 * self.check_interval)
        )
        # Beside each total the runaway check reads: (when, her own process, her workers and other children), in MB.
        self._trend_parts: deque[tuple[float, float, float]] = deque(maxlen=self._runaway.max_samples)
        self._called_runaway = False

    def _copy_last_policy_sample(self) -> dict[str, Any]:
        sample = self._last_policy_sample
        return {**sample, "runaway": dict(sample["runaway"])} if sample else {}

    def health_snapshot(self) -> dict[str, Any]:
        """Return a compact operational view for health probes and dashboards."""
        return {
            "running": self.is_running,
            "task_alive": self._task is not None and not self._task.done(),
            "loop_failure_count": self._loop_failure_count,
            "thresholds_mb": {
                "prune": self.threshold_prune,
                "unload": self.threshold_unload,
                "critical": self.threshold_critical,
            },
            "last_policy_sample": self._copy_last_policy_sample(),
            "last_forecast_reclaim": self._last_forecast_reclaim.copy(),
            "resource_lifecycle": {
                "state": self._model_resource_state,
                "trend_provisional": self._trend_provisional,
                "settle_remaining_s": round(
                    max(0.0, self._model_settle_until - time.monotonic()), 3
                ),
                "allocation_identity": [list(item) for item in self._model_allocation_identity],
            },
            "recent_cleanup_events": list(self._cleanup_events[-10:]),
        }

    async def check(self) -> dict[str, Any]:
        """Run one bounded memory-policy check and return the current health snapshot."""
        await self._enforce_policy()
        return self.health_snapshot()

    def _remember_cleanup_event(
        self, action: str, status: str, detail: str = "", *, performed_cleanup: bool = False,
    ) -> None:
        self._cleanup_events.append(
            {
                "at": time.time(),
                "action": action,
                "status": status,
                "detail": detail[:240],
                "performed_cleanup": performed_cleanup,
            }
        )
        if len(self._cleanup_events) > 40:
            self._cleanup_events = self._cleanup_events[-40:]

        if performed_cleanup:
            self._runaway.record_mitigation()

    def _record_degradation(
        self,
        exc: BaseException,
        *,
        action: str,
        severity: str = "degraded",
    ):
        self._remember_cleanup_event(action, "degraded", f"{type(exc).__name__}: {exc}")
        return record_degradation(
            "memory_governor",
            exc,
            severity=severity,
            action=action,
        )

    @staticmethod
    def _registered_mlx_worker_pids() -> set[int]:
        """Return worker PIDs from the authoritative in-process client registry."""
        module = sys.modules.get("core.brain.llm.mlx_client")
        # Through the registry's own lock — copying it directly iterates a
        # dict another thread registers into, which raises mid-copy.
        clients = _mlx_registry_snapshot(module)
        if not isinstance(clients, dict):
            return set()
        pids: set[int] = set()
        for client in list(clients.values()):
            process = getattr(client, "_process", None)
            try:
                pid = int(getattr(process, "pid", 0) or 0)
                alive = bool(process is not None and process.is_alive())
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
                continue
            if pid > 0 and alive:
                pids.add(pid)
        return pids

    @staticmethod
    def _her_own_model_pids() -> set[int]:
        """The workers serving her own model, the one she answers with: idle between turns, never idle to her.

        LIVE 21 October 2026, watching a video with Bryan: memory went critical, the sweep for idle workers killed hers
        (0% CPU between two remarks) along with the brainstem's, and the rest of the watching had no model to speak
        with. A brainstem, a reflex lane or a helper is shed before the model she is in the middle of talking with."""
        try:
            from core.brain.llm.model_registry import get_runtime_model_path

            hers = os.path.realpath(str(get_runtime_model_path()))
        except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError):
            return set()
        pids: set[int] = set()
        for key, client in _mlx_registry_snapshot(sys.modules.get("core.brain.llm.mlx_client")).items():
            if os.path.realpath(str(key)) != hers:
                continue
            try:
                pid = int(getattr(getattr(client, "_process", None), "pid", 0) or 0)
            except (AttributeError, TypeError, ValueError):
                continue
            if pid > 0:
                pids.add(pid)
        return pids

    @staticmethod
    def _system_pressure_percent() -> float | None:
        try:
            reading = get_resource_observer().memory(include_process_tree=False)
            if (reading.available and reading.provenance.host_observed and reading.total_bytes > 0
                    and math.isfinite(reading.percent) and 0 <= reading.percent <= 100):
                return reading.percent
        except _RSS_SAMPLE_ERRORS as exc:
            logger.debug("System memory observation unavailable: %s", type(exc).__name__)
        return None

    async def _still_critical(self) -> tuple[bool, float | None, float]:
        """Read pressure again after an observed worker shutdown."""
        await asyncio.sleep(2.0)
        sample = await asyncio.to_thread(self._sample_rss_sync)
        sys_percent = await asyncio.to_thread(self._system_pressure_percent)
        measured = sample.measured_lower_bound_mb
        return (sys_percent is not None and sys_percent > 98 or measured > self.threshold_critical,
                sys_percent, measured)

    async def _shed_idle_worker_owner(self, *, forecast: bool = False) -> bool:
        """Reclaim one optional worker under its own idle-only lease."""
        registry = _mlx_registry_snapshot(sys.modules.get("core.brain.llm.mlx_client"))
        primary = self._her_own_model_pids()
        state = resolve_inference_gate(default=None)
        primary_client = getattr(state, "_mlx_client", None)
        ladder = getattr(state, "_fallback_ladder_paths", None)
        if forecast and (not callable(ladder) or (primary_client is None and not primary)):
            return False
        protected = ladder() if callable(ladder) else frozenset()
        reason = "governor_forecast_pressure" if forecast else "governor_critical_pressure"
        seen = set()
        for path, client in registry.items():
            process = getattr(client, "_process", None)
            try:
                try:
                    pid = getattr(process, "pid", None)
                except ValueError:
                    if getattr(process, "_closed", False):
                        continue
                    raise
                unload = getattr(client, "unload_idle_worker", None)
                if (path in protected or client is primary_client or type(pid) is not int or pid <= 0 or pid in primary
                        or pid in seen or not callable(unload)):
                    continue
                seen.add(pid)
                if await unload(reason, expected_process=process) is True:
                    return True
            except _MODEL_UNLOAD_ERRORS as exc:
                self._record_degradation(
                    exc, action="continued after the worker could not prove safe reclamation",
                    severity="warning",
                )
        return False

    def _iter_managed_runtime_processes(self):
        """Yield heavyweight MLX runtime processes owned by Aura.

        Iterates the child tree directly instead of scanning the global
        process table — the full-table scan ran on the event loop and was
        a measurable lag source under memory pressure.
        """
        try:
            children = self._proc.children(recursive=True)
        except _RSS_SAMPLE_ERRORS as exc:
            self._record_degradation(
                exc,
                severity="warning",
                action="skipped managed-runtime RSS scan after child process inspection failed",
            )
            logger.debug("Memory Governor: could not inspect child process tree: %s", exc)
            return

        managed = self._worker_pids_in_the_tree(children)
        for proc in children:
            if proc.pid not in managed:
                continue
            managed = managed - {proc.pid}
            try:
                proc.info = proc.as_dict(attrs=["pid", "memory_info"])
                yield proc
            except _RSS_SAMPLE_ERRORS:
                continue

    def _worker_pids_in_the_tree(self, children=None) -> frozenset[int]:
        """Intersect process observations with the owners' live model allocations."""
        from core.runtime.subprocess_gateway import active_model_worker_handles

        if children is None:
            children = self._proc.children(recursive=True)
        registered = self._registered_mlx_worker_pids()
        for handle in active_model_worker_handles():
            try:
                if (pid := handle.pid) is not None and pid > 0:
                    registered.add(pid)
            except (AttributeError, ValueError):
                continue
        return frozenset(proc.pid for proc in children if proc.pid in registered)

    def _managed_runtime_rss_mb(self) -> float:
        total_mb = 0.0
        for proc in self._iter_managed_runtime_processes():
            try:
                mem_info = proc.info.get('memory_info')
                pid = int(proc.info.get("pid", getattr(proc, "pid", 0)) or 0)
                if pid > 0:
                    total_mb += process_memory_bytes(pid) / (1024 * 1024)
                else:
                    rss = (
                        getattr(mem_info, 'rss', 0)
                        if mem_info is not None
                        else proc.memory_info().rss
                    )
                    total_mb += rss / (1024 * 1024)
            except _PROCESS_INSPECTION_ERRORS:
                continue
        return total_mb

    @staticmethod
    def _model_lifecycle_snapshot() -> dict[str, Any]:
        """Read passive model lifecycle plus a stable resident-allocation identity."""
        try:
            from core.runtime.runtime_pressure import _model_resource_lifecycle_snapshot

            return _model_resource_lifecycle_snapshot()
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
            return {}

    def _update_runaway_lifecycle(
        self, now: float, *, worker_pids: frozenset[int] | None = None,
    ) -> tuple[str, bool]:
        if worker_pids is not None:
            self._sampled_worker_pids = worker_pids
        snapshot = self._model_lifecycle_snapshot()
        reported = snapshot.get("state")
        if not isinstance(reported, str) or not reported:
            self._trend_provisional = True
            return "unavailable", True
        reported = reported.lower()
        identity = tuple(snapshot.get("allocation_identity") or ()) + tuple(
            ("worker", pid) for pid in sorted(self._sampled_worker_pids))
        previous_state = self._model_resource_state
        boundary = reported != previous_state or identity != self._model_allocation_identity

        if boundary:
            reason = ("Resident allocation changed" if reported == previous_state
                      else f"Resource lifecycle changed from {previous_state} to {reported}")
            self._reset_trend(baseline_reason=reason)
            self._model_resource_state = reported
            self._model_allocation_identity = identity
            if reported == "model_loading":
                self._model_settle_until = 0.0
            elif previous_state == "model_loading" or identity:
                self._model_settle_until = now + self._model_settling_s
            else:
                self._model_settle_until = 0.0
            logger.info("Memory Governor: %s. Starting a new trend baseline.", reason)

        if reported == "model_loading":
            state = "model_loading"
            provisional = True
        elif now < self._model_settle_until:
            state = "settling"
            provisional = True
        else:
            state = reported
            provisional = False

        # A boundary already cleared the baseline. Re-clearing on every
        # provisional poll also reset the state-change reporter, so one wait
        # could generate an endless sequence of identical unknown events.
        self._trend_provisional = provisional
        return state, provisional

    def _reset_trend(self, *, baseline_reason: str = "") -> None:
        self._runaway.reset(baseline_reason=baseline_reason)
        self._trend_parts.clear()
        self._called_runaway = False

    async def _observe_trend(self, core_mb: float, runtime_mb: float) -> RunawayVerdict:
        """The runaway check's verdict on the managed total, with her own process and her workers kept apart beside it.

        When it first calls a runaway, it says which of the two grew over the stretch the check judged and what each
        worker holds. LIVE 16 November 2026, 07:23 local: "growing 26559.4/h now ... projected to breach ceiling 49152
        in 15min" refused her consequential work, the total settled four minutes later, and nothing said what had grown;
        the memory sentinel's ring keeps half an hour.
        """
        now = time.time()
        if self._runaway.observe(core_mb + runtime_mb, now):
            self._trend_parts.clear()
            self._called_runaway = False
        elif self._trend_parts and self._trend_parts[-1][0] == now:
            self._trend_parts.pop()
        self._trend_parts.append((now, core_mb, runtime_mb))
        verdict = self._runaway.assess(now)
        if verdict.is_runaway() and not self._called_runaway:
            await asyncio.to_thread(self._say_what_grew, tuple(self._trend_parts))
        self._called_runaway = verdict.is_runaway()
        return verdict

    def _workers_now(self) -> list[tuple[float, int, str]]:
        """Each of her workers and other children, the largest first: what it holds now in MB, its pid, and which model it
        runs with what its MLX held when it last answered, where it runs one."""
        models = {}
        now = time.monotonic_ns()
        for key, client in _mlx_registry_snapshot(sys.modules.get("core.brain.llm.mlx_client")).items():
            pid = getattr(getattr(client, "_process", None), "pid", None)
            if isinstance(pid, int):
                models[pid] = os.path.basename(str(key).rstrip("/"))
                held_by_mlx = getattr(client, "_last_mlx_memory", None)
                if isinstance(held_by_mlx, dict) and held_by_mlx.get("worker_pid") == pid:
                    sampled = held_by_mlx.get("sampled_at_ns")
                    active, cache = held_by_mlx.get("active_bytes"), held_by_mlx.get("cache_bytes")
                    if (type(sampled) is int and 0 < sampled <= now
                            and type(active) is int and active >= 0 and type(cache) is int and cache >= 0):
                        age = (now - sampled) / 1e9
                        models[pid] += (
                            f" (MLX sampled {age:.1f}s ago: {active / 2 ** 20:.0f} MB in use, "
                            f"{cache / 2 ** 20:.0f} MB kept for reuse)"
                        )
        held = []
        for proc in self._iter_managed_runtime_processes():
            pid = int(proc.info.get("pid") or 0)
            try:
                held.append((process_memory_bytes(pid) / (1024 * 1024), pid, models.get(pid, "")))
            except _RSS_SAMPLE_ERRORS:
                continue
        return sorted(held, reverse=True)

    def what_it_measured(self) -> dict[str, Any]:
        """Her memory as this governor measured it, for her to read: each sample it holds over the stretch its runaway
        check judges, oldest first, her own process and her workers kept apart; each worker now; and how it stands.
        LIVE 27 November 2026 her goal of steadying herself stopped short of a change for want of one: "I have no live
        RSS or process probe", and she asked Bryan for a sample."""
        latest = self._copy_last_policy_sample()
        return {"samples": [(at, round(core, 1), round(runtime, 1)) for at, core, runtime in self._trend_parts.copy()],
                "workers_now": [(round(mb, 1), pid, name) for mb, pid, name in self._workers_now()],
                "state": self._model_resource_state,
                "last_policy_sample": latest,
                "last_forecast_reclaim": self._last_forecast_reclaim.copy(),
                "thresholds_mb": {"prune": self.threshold_prune, "unload": self.threshold_unload, "critical": self.threshold_critical},
                "recent_cleanup_events": list(self._cleanup_events[-10:])}

    def _say_what_grew(self, parts: tuple[tuple[float, float, float], ...]) -> None:
        if len(parts) < 2:
            return
        span = parts[-1][0] - parts[0][0]
        since = parts[-1][0] - span * self._runaway.policy.confirm_fraction
        began = next(part for part in parts if part[0] >= since)
        held = self._workers_now()
        logger.critical(
            "RUNAWAY, what grew over its last %.0f min: her own process %+.0f MB (now %.0f MB), her workers and other "
            "children %+.0f MB (now %.0f MB); workers now: %s",
            (parts[-1][0] - began[0]) / 60.0, parts[-1][1] - began[1], parts[-1][1], parts[-1][2] - began[2],
            parts[-1][2],
            ", ".join(f"{name or 'pid ' + str(pid)} {mb:.0f} MB" for mb, pid, name in held) or "none",
        )
        if parts[-1][1] > began[1]:
            from core.runtime.memory_infra import DetailLevel, get_memory_infra

            infra = get_memory_infra()
            infra.dump(DetailLevel.LIGHT)
            report = infra.leak_report(window_s=parts[-1][0] - began[0])
            if report.get("available"):
                logger.info(
                    "Runaway main process attribution (%s, %.0fs): %s",
                    report["process_basis"], report["elapsed_s"], report["narrative"],
                )
            else:
                logger.info("Runaway main process attribution unavailable for this window: %s", report["reason"])

    async def start(self):
        """Start the governor loop."""
        self.is_running = True
        try:
            from core.utils.task_tracker import get_task_tracker

            self._task = get_task_tracker().create_task(
                self._run_loop(),
                name="aura.memory_governor",
            )
        except (ImportError, AttributeError, RuntimeError):
            self._task = get_task_tracker().create_task(self._run_loop(), name="aura.memory_governor")
        logger.info("Memory Governor active. Thresholds: Prune=%dMB, Unload=%dMB, Critical=%dMB", 
                    self.threshold_prune, self.threshold_unload, self.threshold_critical)

    async def stop(self):
        """Stop the governor loop."""
        self.is_running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError as _e:
                logger.debug('Ignored asyncio.CancelledError in memory_governor.py: %s', _e)
            finally:
                self._task = None
        
        # v8.1.0: Ensure total cleanup of any leaked worker handles (ORPHAN-05/07)
        try:
            await self._critical_cleanup(reason="shutdown")
            logger.info("Memory Governor shutdown complete. All worker handles purged.")
        except (RuntimeError, AttributeError, TypeError, ValueError) as e:
            self._record_degradation(
                e,
                action="completed memory-governor shutdown after critical cleanup failed",
            )
            logger.error("Error during Memory Governor shutdown: %s", e)

    async def _run_loop(self):
        """Periodic resource check and enforcement."""
        while self.is_running:
            try:
                await self._enforce_policy()
                await self._periodic_vector_prune()
                await self._periodic_db_vacuum()
                self._loop_failure_count = 0
                await asyncio.sleep(self.check_interval)
            except asyncio.CancelledError:
                break
            # TimeoutError: the policy lane could not be taken within lockdep's budget, which lockdep has reported.
            except (RuntimeError, AttributeError, TypeError, ValueError, TimeoutError) as e:
                self._loop_failure_count += 1
                self._record_degradation(
                    e,
                    action=(
                        "backed off memory-governor loop after policy failure "
                        f"#{self._loop_failure_count}"
                    ),
                )
                logger.error("Memory Governor loop error: %s", e)
                if self._loop_failure_count >= 3:
                    reclaimed = await asyncio.to_thread(gc.collect)
                    self._remember_cleanup_event(
                        "loop_failure_gc",
                        "ok",
                        f"collected={reclaimed}",
                        performed_cleanup=True,
                    )
                await asyncio.sleep(10)

    def _sample_rss_sync(self) -> ProcessMemorySample:
        """Read each member of one process tree. Missing members remain missing."""
        core_mb = None
        root_pid = self._proc.pid
        try:
            observed = process_memory_bytes(root_pid)
            if observed > 0:
                core_mb = observed / 2**20
        except _RSS_SAMPLE_ERRORS as exc:
            logger.debug("Core memory observation unavailable: %s", type(exc).__name__)

        children_mb = 0.0
        complete = True
        worker_pids = None
        exited = set()
        seen = {root_pid}
        try:
            children = tuple(self._proc.children(recursive=True))
        except _RSS_SAMPLE_ERRORS as exc:
            logger.debug("Child process inventory unavailable: %s", type(exc).__name__)
            children = ()
            complete = False
        else:
            try:
                worker_pids = self._worker_pids_in_the_tree(children)
            except _RSS_SAMPLE_ERRORS as exc:
                logger.debug("Worker inventory unavailable: %s", type(exc).__name__)

        for child in children:
            if child.pid in seen:
                continue
            seen.add(child.pid)
            try:
                child_bytes = process_memory_bytes(child.pid)
                if child_bytes <= 0:
                    complete = False
                else:
                    children_mb += child_bytes / 2**20
            except psutil.NoSuchProcess:
                # The process exited during the walk, so it has no resident pages.
                exited.add(child.pid)
                continue
            except _RSS_SAMPLE_ERRORS as exc:
                complete = False
                logger.debug("Child memory observation unavailable: %s", type(exc).__name__)

        return ProcessMemorySample(
            core_mb, children_mb if complete else None, (core_mb or 0.0) + children_mb,
            worker_pids=worker_pids - exited if worker_pids is not None else None,
        )

    async def _enforce_policy(self):
        """Serialize asynchronous callers through one pressure decision and effect."""
        async with self._policy_lane:
            await self._enforce_policy_once()

    async def _enforce_policy_once(self):
        now = time.monotonic()
        # 1. Check Process Memory (sampled off-loop: child-tree RSS walks
        # hit the disk/kernel hard during swap pressure and must never
        # block the event loop).
        sample = await asyncio.to_thread(self._sample_rss_sync)
        rss_mb, runtime_rss_mb = sample.core_mb, sample.children_mb
        measured_mb = sample.measured_lower_bound_mb
        sys_percent = await asyncio.to_thread(self._system_pressure_percent)
        sampled_at = time.time()
        prior_reclaim = self._last_forecast_reclaim
        if (prior_reclaim.get("state") == "awaiting_observation"
                and sampled_at > prior_reclaim["completed_at"] and sample.complete):
            self._last_forecast_reclaim = {
                **prior_reclaim,
                "state": "observed",
                "observed_at": sampled_at,
                "managed_after_mb": measured_mb,
                "managed_change_mb": measured_mb - prior_reclaim["managed_before_mb"],
            }
        policy_sample = {
            "core_rss_mb": rss_mb,
            "runtime_rss_mb": runtime_rss_mb,
            "managed_rss_mb": measured_mb if sample.complete else None,
            "managed_rss_lower_bound_mb": measured_mb,
            "system_percent": sys_percent,
            "sampled_at": sampled_at,
        }

        lifecycle_state, trend_provisional = self._update_runaway_lifecycle(now, worker_pids=sample.worker_pids)
        policy_sample["resource_lifecycle"] = lifecycle_state
        policy_sample["trend_provisional"] = trend_provisional

        # Trend, not just level. The thresholds below are level-triggered: at
        # the ~242MB/h growth the 4h soak measured, the 28GB prune trigger is
        # DAYS away — the trend is unmistakable the whole time and nothing looks
        # at it. Worse, when pruning fires and RSS keeps climbing, this loop
        # just prunes again forever, emitting a receipt each time saying it
        # handled things. This is what turns "the mitigation is not working"
        # into an actual hard failure instead of a nicer log line.
        forecast_reclaim = False
        if not sample.complete:
            if not self._trend_has_gap:
                self._reset_trend()
                self._trend_has_gap = True
            runaway_status = self._runaway.assess().to_dict()
            runaway_status.update(state="unknown", reason="complete process-tree memory observation unavailable")
        elif trend_provisional:
            verdict = self._runaway.assess()
            runaway_status = verdict.to_dict()
            runaway_status.update(
                {
                    "state": "provisional",
                    "reason": f"resource_lifecycle:{lifecycle_state}",
                }
            )
        else:
            if self._trend_has_gap:
                self._reset_trend()
                self._trend_has_gap = False
            assert rss_mb is not None and runtime_rss_mb is not None
            verdict = await self._observe_trend(rss_mb, runtime_rss_mb)
            runaway_status = verdict.to_dict()
            forecast_reclaim = (
                verdict.is_runaway() and verdict.projected_breach_s is not None
                and verdict.projected_breach_s <= self._runaway.policy.projection_horizon_s
            )
        policy_sample["runaway"] = runaway_status
        policy_sample["protected_reclaim_from_forecast"] = forecast_reclaim
        self._last_policy_sample = policy_sample

        pressure = sys_percent if sys_percent is not None else -math.inf
        if pressure > 98.0 or measured_mb > self.threshold_critical:
            logger.critical("Critical memory observed (host percent %s, process tree at least %.0f MB).",
                            sys_percent, measured_mb)

            if (now - self._last_critical_action_time) >= self.critical_cooldown_s:
                self._last_critical_action_time = now
                if await self._shed_idle_worker_owner():
                    self._remember_cleanup_event("idle_worker_release", "ok", "one worker stopped",
                                                 performed_cleanup=True)
                    critical, sys_percent, measured_mb = await self._still_critical()
                    if not critical:
                        return
                logger.critical(
                    "Emergency memory cleanup (host percent %s, process tree at least %.0f MB).",
                    sys_percent,
                    measured_mb,
                )
                await self._critical_cleanup()
            else:
                logger.debug("Memory Governor: critical cleanup cooldown active.")
        elif forecast_reclaim or pressure >= 88.0 or measured_mb > self.threshold_unload:
            should_unload = (
                forecast_reclaim
                or pressure >= 88.0
                or measured_mb >= (self._last_unload_rss_mb + self.unload_hysteresis_mb)
                or self._last_unload_rss_mb == 0.0
            )
            if (now - self._last_unload_action_time) >= self.unload_cooldown_s and should_unload:
                logger.warning(
                    "Reclaiming optional model resources at %.2f MB. Admission: %s.",
                    measured_mb, "confirmed forecast of the memory ceiling" if forecast_reclaim else "measured pressure",
                )
                self._last_unload_action_time = now
                self._last_unload_rss_mb = measured_mb
                if forecast_reclaim and pressure < 88.0 and measured_mb <= self.threshold_unload:
                    # Forecast-only pressure can release an optional idle worker.
                    # Keep the foreground and fallback lanes reserved here.
                    stopped = await self._shed_idle_worker_owner(forecast=True)
                    self._last_forecast_reclaim = {
                        "state": "awaiting_observation" if stopped else "no_worker_released",
                        "forecast_at": sampled_at,
                        "completed_at": time.time(),
                        "managed_before_mb": measured_mb,
                        "projected_breach_s": runaway_status["projected_breach_s"],
                    }
                    self._remember_cleanup_event("forecast_worker_release", "ok" if stopped else "skipped",
                                                 performed_cleanup=stopped)
                else:
                    await self._unload_models(protect_chat=True)
            else:
                logger.debug("Memory Governor: unload skipped (cooldown or stable baseline).")
        elif pressure >= 84.0 or measured_mb > self.threshold_prune:
            should_prune = (
                pressure >= 84.0
                or measured_mb >= (self._last_prune_rss_mb + self.prune_hysteresis_mb)
                or self._last_prune_rss_mb == 0.0
            )
            if (now - self._last_prune_action_time) >= self.prune_cooldown_s and should_prune:
                logger.info(
                    "Memory pruning triggered (host percent %s, process tree at least %.0f MB).",
                    sys_percent,
                    measured_mb,
                )
                await self._prune_memory()
                self._last_prune_action_time = now
                self._last_prune_rss_mb = measured_mb
            else:
                logger.debug("Memory Governor: prune skipped (cooldown or stable baseline).")

    async def _prune_memory(self) -> dict[str, int]:
        """Trigger strategic forgetting in vector and dual memory without cross-lane blockage."""
        result = {"episodes_evaporated": 0, "vectors_pruned": 0}
        mm = getattr(self.orchestrator, "memory_manager", None)
        if mm is None:
            self._remember_cleanup_event("prune_memory", "skipped", "memory_manager unavailable")
            return result

        dm = getattr(mm, "dual_memory", None)
        errors = (sqlite3.Error, OSError, RuntimeError, AttributeError, TypeError, ValueError)
        failed_lanes = []
        performed_cleanup = False
        if dm:
            try:
                episodic = getattr(dm, "episodic", None)
                if episodic and getattr(dm, "vault_key", None):
                    result["episodes_evaporated"] = await asyncio.to_thread(episodic.prune_expired)
                    performed_cleanup = True
                    if result["episodes_evaporated"] > 0:
                        logger.info(
                            "Hawking Decay: Evaporated %d forgotten episodes.",
                            result["episodes_evaporated"],
                        )
            except errors as e:
                failed_lanes.append("episodic")
                self._record_degradation(
                    e,
                    action="continued vector pruning after dual-memory Hawking decay failed",
                )
                logger.error("Dual-memory pruning failed: %s", e)

        vector = getattr(mm, "vector", None)
        if vector:
            try:
                pruned = await asyncio.to_thread(vector.prune_low_salience, threshold_days=30, min_salience=-0.2)
                performed_cleanup = True
                result["vectors_pruned"] = int(pruned or 0)
                if result["vectors_pruned"] > 0:
                    logger.info("Pruned %d low-salience vectors.", result["vectors_pruned"])
            except errors as e:
                failed_lanes.append("vector")
                self._record_degradation(
                    e,
                    action="completed memory prune pass after vector pruning failed",
                )
                logger.error("Vector memory pruning failed: %s", e)

        self._remember_cleanup_event(
            "prune_memory",
            "degraded" if failed_lanes else "ok",
            f"episodes={result['episodes_evaporated']} vectors={result['vectors_pruned']}"
            + (f" failed={','.join(failed_lanes)}" if failed_lanes else ""),
            performed_cleanup=performed_cleanup,
        )
        return result

    async def _unload_models(self, *, protect_chat: bool = False) -> dict[str, int]:
        """Unload LLM models from VRAM/RAM while keeping each recovery lane independent."""
        result = {
            "router_unloaded": 0,
            "background_workers_shed": 0,
            "mlx_runtime_lanes_rebooted": 0,
            "mlx_cache_cleared": 0,
            "cognitive_nucleus_unloaded": 0,
        }

        llm_router = getattr(self.orchestrator, "llm_router", None)
        if not protect_chat and llm_router and hasattr(llm_router, "unload_models"):
            try:
                await llm_router.unload_models()
                result["router_unloaded"] = 1
                logger.info("LLM models unloaded from memory.")
            except _MODEL_UNLOAD_ERRORS as e:
                self._record_degradation(
                    e,
                    action="continued model unload sweep after llm_router unload failed",
                )
                logger.error("LLM router unload failed: %s", e)

        try:

            gate = resolve_inference_gate()
            if gate and hasattr(gate, "_shed_background_workers_for_memory_pressure"):
                if protect_chat:
                    before = gate.last_shed_receipt()
                    await gate._shed_background_workers_for_memory_pressure(reason="protected_foreground_shed")
                    receipt = gate.last_shed_receipt()
                    if receipt != before and receipt.get("reason") == "protected_foreground_shed":
                        result["background_workers_shed"] = int(receipt.get("shed") or 0)
                else:
                    await gate._shed_background_workers_for_memory_pressure()
                    result["background_workers_shed"] = 1
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as e:
            self._record_degradation(
                e,
                severity="warning",
                action="continued model unload sweep without inference-gate background shedding",
            )
            logger.debug("InferenceGate background shed skipped: %s", e)

        try:
            from core.runtime.mlx_memory_guard import reclaim_resident_mlx_cache

            if await asyncio.to_thread(reclaim_resident_mlx_cache):
                result["mlx_cache_cleared"] = 1
                logger.info("Released the resident process's MLX buffer cache.")
        except _MODEL_UNLOAD_ERRORS as e:
            self._record_degradation(
                e,
                action="continued model unload sweep after MLX cache reclamation failed",
            )
            logger.debug("MLX cache reclaim skipped: %s", e)

        ce = getattr(self.orchestrator, "cognitive_engine", None)
        nucleus = getattr(ce, "nucleus", None) if ce else None
        if not protect_chat and nucleus and hasattr(nucleus, "unload_models"):
            try:
                await nucleus.unload_models()
                result["cognitive_nucleus_unloaded"] = 1
            except _MODEL_UNLOAD_ERRORS as e:
                self._record_degradation(
                    e,
                    action="completed model unload sweep after cognitive nucleus unload failed",
                )
                logger.error("Cognitive nucleus unload failed: %s", e)

        self._remember_cleanup_event("unload_models", "ok", str(result), performed_cleanup=any(result.values()))
        return result

    async def _periodic_db_vacuum(self):
        """Prevents SQLite file bloat and fragmentation without locking the loop."""
        try:
            from core.resilience.database_coordinator import get_db_coordinator
            db_coord = get_db_coordinator()
            # v50: Only vacuum if we haven't in 24 hours (86400s)
            if time.monotonic() - self._last_vacuum_time > 86400:
                logger.info("[MEMORY] Starting scheduled DB vacuum (Safe/Non-blocking)...")
                # We use to_thread because VACUUM is a heavy synchronous SQLite command
                await asyncio.to_thread(db_coord.vacuum_all_databases)
                self._last_vacuum_time = time.monotonic()
        except (ImportError, AttributeError, RuntimeError) as e:
            self._record_degradation(
                e,
                severity="warning",
                action="scheduled database vacuum skipped after coordinator failure",
            )
            logger.error("VACUUM Failed: %s", e)

    async def _periodic_vector_prune(self):
        """Prune low-salience memories on a real schedule, not only under pressure."""
        try:
            if time.monotonic() - self._last_vector_prune_time <= self.vector_prune_interval_s:
                return
            await self._prune_memory()
            self._last_vector_prune_time = time.monotonic()
        except (RuntimeError, AttributeError, TypeError, ValueError) as e:
            self._record_degradation(
                e,
                action="left vector-prune schedule unchanged after periodic prune failure",
            )
            logger.error("Periodic vector prune failed: %s", e)

    def _terminate_shutdown_workers(self) -> int:
        killed = 0
        for process in self._iter_managed_runtime_processes():
            try:
                process.kill()
                killed += 1
            except _PROCESS_TERMINATION_ERRORS as exc:
                self._record_degradation(
                    exc, action="continued orderly shutdown after worker termination failed",
                    severity="warning",
                )
        return killed

    async def _critical_cleanup(self, *, reason: str = "pressure"):
        """Reclaim owned memory, reserving process termination for shutdown."""
        unload_result = await self._unload_models(protect_chat=(reason != "shutdown"))
        killed = 0
        if reason == "shutdown":
            killed = await asyncio.to_thread(self._terminate_shutdown_workers)

        # Integrated Adrenaline Surge: Signal distress to AffectEngine
        if reason != "shutdown":
            try:
                from core.container import ServiceContainer
                affect = ServiceContainer.get("affect", default=None)
                if affect and hasattr(affect, "react"):
                    get_task_tracker().create_task(
                        affect.react(
                            "critical_resource_exhaustion",
                            {
                                "source": "memory_governor",
                                "intensity": 1.0,
                                "evidence": {"kind": "resource_governor", "reason": reason},
                            },
                        ),
                        name="memory_governor.affect_resource_exhaustion",
                    )
            except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as e:
                self._record_degradation(
                    e,
                    severity="warning",
                    action="continued critical cleanup without affect distress signal",
                )
                logger.debug("Failed to trigger adrenaline surcharge: %s", e)

        prune_result = await self._prune_memory()

        # Trigger explicit GC
        collected = await asyncio.to_thread(gc.collect)

        # Signal metabolism engine to slow down
        try:
            from core.container import ServiceContainer
            metabolism = ServiceContainer.get("metabolic_monitor", default=None)
            if metabolism and hasattr(metabolism, "force_rest"):
                await metabolism.force_rest(duration=300)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as e:
            self._record_degradation(
                e,
                severity="warning",
                action="continued critical cleanup without metabolic rest signal",
            )
            capture_and_log(e, {'module': __name__})

        # The allocator can be reclaimed without rebinding Metal. Let the
        # device owner wake the compiler if a later operation needs it.
        status = "ok"
        observation = ""
        if reason != "shutdown":
            status = "pressure_unobserved"
            try:
                following = await asyncio.to_thread(get_memory_pressure_snapshot, force_refresh=True)
                if following.observation_available:
                    status = "still_critical" if following.critical else "below_critical"
                    observation = f" after={following.process_rss_gb:.2f} GB ({following.level})"
            except _RSS_SAMPLE_ERRORS as exc:
                self._record_degradation(
                    exc, action="recorded cleanup without a fresh pressure observation",
                )

        self._remember_cleanup_event(
            "critical_cleanup",
            status,
            f"killed={killed} gc={collected}{observation} unload={unload_result} prune={prune_result}",
            performed_cleanup=bool(killed or collected),
        )
