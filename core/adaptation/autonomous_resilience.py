"""Autonomous resilience mesh for Aura.

This module pushes Aura's adaptive immunity beyond bounded runtime repair:

1. Static fault auditing for preventable bug classes.
2. Runtime watchdog harvesting for stalls / deadlock pressure / task pressure.
3. Integration auditing and auto-wiring of health probes + repair handlers.
4. Verifier-guided patch execution through the existing self-modification engine.

The goal is not to pretend Aura can *guarantee* perfect universal repair.
The goal is to make her dramatically better at surfacing risk honestly,
preempting common failures, and turning repair proposals into validated action.
"""
from __future__ import annotations

import ast
import asyncio
import inspect
import logging
import os
import re
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.runtime.component_health import ComponentHealth, HealthProbe
from core.runtime.errors import record_degradation
from core.runtime.recovery_effect import (
    RecoveryAction,
    RecoveryEffect,
    RepairDisposition,
    RepairStrategy,
)

logger = logging.getLogger("Aura.AutonomousResilience")

__all__ = [
    "AutonomousResilienceMesh",
    "IntegrationAuditor",
    "RuntimeWatchdogAuditor",
    "SecurityImmuneAuditor",
    "StaticFaultAuditor",
    "VerifierGuidedRepairPipeline",
    "get_autonomous_resilience_mesh",
]

_FINDING_SCORES = {
    "info": 0.20,
    "warning": 0.45,
    "error": 0.70,
    "critical": 0.92,
}


#: Services whose health cannot be read, each with the reason, so a periodic
#: probe reports the gap once instead of on every tick.
_reported_uninstrumented: dict[str, str] = {}


def uninstrumented_services() -> dict[str, str]:
    """The services scored as unknown health so far, and why."""
    return dict(sorted(_reported_uninstrumented.items()))


def _report_uninstrumented(instance: Any, reason: str) -> ComponentHealth:
    """Surface an unreadable health contract as a gap in observation.

    A service that reports no health of its own is a gap in what can be
    observed, not a fault in the running process, so it is kept in the mesh's
    status and logged rather than recorded as a degradation. Recorded as one,
    each service was counted against runtime health: LIVE 8 November 2026,
    "autonomous_resilience: 163 degradations in the last 30m" in the first
    seventeen minutes of a process, none logged because each was at debug,
    while the count kept proof integrity marked degraded.
    """
    name = type(instance).__name__
    if name not in _reported_uninstrumented:
        _reported_uninstrumented[name] = reason
        logger.info(
            "Health of %s cannot be read (%s); scored as unknown rather than as healthy.",
            name,
            reason,
        )
    return ComponentHealth(None, reason)


#: What a health probe reads, in the order it prefers them.
_HEALTH_READINGS = ("observe_health", "health_score", "get_vitality", "is_healthy", "get_status")


def _readable(instance: Any, name: str, *, asynchronous: bool = False) -> bool:
    """Whether a service exposes a zero-argument reading.

    A coroutine function's call returns a coroutine, not a reading; the probe dropped it unawaited. LIVE: her drive
    engine's async get_status, 620 "coroutine 'MotivationEngine.get_status' was never awaited" warnings in her log.
    """
    method = getattr(instance, name, None)
    if not callable(method) or (not asynchronous and inspect.iscoroutinefunction(method)):
        return False
    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        return False
    try:
        signature.bind()
    except TypeError:
        return False
    return True


def _score_for_severity(severity: str) -> float:
    return float(_FINDING_SCORES.get(str(severity or "warning").lower(), 0.45))


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    return repr(value)


@dataclass
class ResilienceFinding:
    kind: str
    severity: str
    subsystem: str
    message: str
    file_path: str | None = None
    line: int | None = None
    can_auto_patch: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def score(self) -> float:
        return _score_for_severity(self.severity)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "kind": self.kind,
            "severity": self.severity,
            "subsystem": self.subsystem,
            "message": self.message,
            "file_path": self.file_path,
            "line": self.line,
            "can_auto_patch": self.can_auto_patch,
            "score": round(self.score, 4),
            "metadata": _json_safe(self.metadata),
        }
        return payload


class StaticFaultAuditor:
    """Cheap AST-based scanning for high-value preventable bug classes."""

    _BLOCKING_CALLS = {
        ("time", "sleep"): "async_blocking_time_sleep",
        ("requests", "get"): "async_blocking_requests",
        ("requests", "post"): "async_blocking_requests",
        ("requests", "put"): "async_blocking_requests",
        ("requests", "delete"): "async_blocking_requests",
        ("subprocess", "run"): "async_blocking_subprocess",
        ("subprocess", "Popen"): "async_blocking_subprocess",
    }

    def __init__(self, base_dir: str | Path):
        self.base_dir = Path(base_dir).resolve()

    def audit_codebase(
        self,
        *,
        paths: Sequence[str | Path] | None = None,
        limit: int = 64,
    ) -> list[ResilienceFinding]:
        findings: list[ResilienceFinding] = []
        target_paths: Iterable[Path]
        if paths:
            target_paths = [self._resolve_path(path) for path in paths]
        else:
            target_paths = (path for path in (self.base_dir / "core").rglob("*.py"))

        for path in target_paths:
            if len(findings) >= limit:
                break
            if not path.exists() or path.suffix != ".py":
                continue
            try:
                findings.extend(self.audit_file(path))
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation('autonomous_resilience', exc)
                logger.debug("Static fault audit skipped for %s: %s", path, exc)
            if len(findings) >= limit:
                break
        findings.sort(key=lambda item: item.score, reverse=True)
        return findings[:limit]

    def audit_file(self, path: str | Path) -> list[ResilienceFinding]:
        resolved = self._resolve_path(path)
        try:
            source = resolved.read_text(encoding="utf-8")
        except (RuntimeError, AttributeError, TypeError, ValueError):
            source = resolved.read_text(errors="ignore")
        tree = ast.parse(source, filename=str(resolved))
        parents = self._parent_map(tree)
        rel_path = self._relative_path(resolved)
        findings: list[ResilienceFinding] = []

        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                issue = self._zero_division_issue(node, rel_path, parents)
                if issue is not None:
                    findings.append(issue)
            elif isinstance(node, ast.AsyncFunctionDef):
                findings.extend(self._audit_async_function(node, rel_path))

        return findings

    def _audit_async_function(
        self,
        node: ast.AsyncFunctionDef,
        rel_path: str,
    ) -> list[ResilienceFinding]:
        findings: list[ResilienceFinding] = []
        has_await_cache: dict[int, bool] = {}

        for subnode in ast.walk(node):
            if isinstance(subnode, ast.Call):
                fq_name = self._call_name(subnode)
                issue_kind = self._BLOCKING_CALLS.get(fq_name)
                if issue_kind:
                    findings.append(
                        ResilienceFinding(
                            kind=issue_kind,
                            severity="error" if issue_kind == "async_blocking_time_sleep" else "warning",
                            subsystem="runtime",
                            message=(
                                f"async function '{node.name}' performs blocking call "
                                f"{fq_name[0]}.{fq_name[1]}()"
                            ),
                            file_path=rel_path,
                            line=getattr(subnode, "lineno", None),
                            can_auto_patch=(issue_kind == "async_blocking_time_sleep"),
                            metadata={"function": node.name},
                        )
                    )
            elif isinstance(subnode, ast.While) and self._is_constant_true(subnode.test):
                has_await = has_await_cache.setdefault(id(subnode), self._contains_await(subnode))
                if not has_await:
                    findings.append(
                        ResilienceFinding(
                            kind="async_busy_loop",
                            severity="critical",
                            subsystem="runtime",
                            message=f"async function '{node.name}' contains a busy loop with no await",
                            file_path=rel_path,
                            line=getattr(subnode, "lineno", None),
                            metadata={"function": node.name},
                        )
                    )

        return findings

    def _zero_division_issue(
        self,
        node: ast.BinOp,
        rel_path: str,
        parents: dict[ast.AST, ast.AST],
    ) -> ResilienceFinding | None:
        right = node.right
        operator = {
            ast.Div: "/",
            ast.FloorDiv: "//",
            ast.Mod: "%",
        }.get(type(node.op), "/")
        function_name = self._enclosing_function_name(node, parents)

        if isinstance(right, ast.Constant) and right.value == 0:
            return ResilienceFinding(
                kind="definite_zero_division",
                severity="critical",
                subsystem="codebase",
                message=f"definite {operator} zero operation detected",
                file_path=rel_path,
                line=getattr(node, "lineno", None),
                metadata={"function": function_name},
            )

        if isinstance(right, ast.Call) and isinstance(right.func, ast.Name) and right.func.id in {"len", "count"}:
            return ResilienceFinding(
                kind="possible_zero_division",
                severity="warning",
                subsystem="codebase",
                message=f"division by {right.func.id}(...) may be zero without an explicit guard",
                file_path=rel_path,
                line=getattr(node, "lineno", None),
                metadata={"function": function_name},
            )

        if isinstance(right, ast.Name) and re.search(
            r"(count|len|size|total|denom|denominator|divisor|workers?)$",
            right.id,
            re.IGNORECASE,
        ):
            return ResilienceFinding(
                kind="possible_zero_division",
                severity="warning",
                subsystem="codebase",
                message=f"division by '{right.id}' may require a zero guard",
                file_path=rel_path,
                line=getattr(node, "lineno", None),
                metadata={"function": function_name, "divisor": right.id},
            )
        return None

    @staticmethod
    def _call_name(node: ast.Call) -> tuple[str, str] | None:
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            return node.func.value.id, node.func.attr
        return None

    @staticmethod
    def _is_constant_true(node: ast.AST) -> bool:
        return isinstance(node, ast.Constant) and bool(node.value) is True

    @staticmethod
    def _contains_await(node: ast.AST) -> bool:
        return any(isinstance(child, ast.Await) for child in ast.walk(node))

    @staticmethod
    def _parent_map(tree: ast.AST) -> dict[ast.AST, ast.AST]:
        parents: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent
        return parents

    @staticmethod
    def _enclosing_function_name(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> str:
        current = node
        while current in parents:
            current = parents[current]
            if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return current.name
        return "<module>"

    def _resolve_path(self, path: str | Path) -> Path:
        """Resolve a scan/repair target, confined to the repository.

        An absolute path used to be returned as-is and a relative one was
        joined without a containment check, so ``../../`` or ``/etc/...``
        escaped base_dir entirely — letting the auditor scan outside the repo
        and, worse, mint repair candidates pointing at files the mesh has no
        business rewriting. Every path is now canonicalised (which collapses
        ``..`` and resolves symlinks) and must live under base_dir.
        """
        base = Path(self.base_dir).resolve()
        candidate = Path(path)
        resolved = (candidate if candidate.is_absolute() else base / candidate).resolve()
        try:
            resolved.relative_to(base)
        except ValueError as exc:
            raise ValueError(
                f"path escapes the repository boundary: {resolved}"
            ) from exc
        return resolved

    def _relative_path(self, path: Path) -> str:
        try:
            return str(path.resolve().relative_to(self.base_dir))
        except (RuntimeError, AttributeError, TypeError, ValueError):
            return str(path)


@dataclass
class _WiredService:
    source: str
    instance: Any
    probe: Callable[[], Any] | None = None
    missing_instrumentation: str = ""
    repairs: dict[RepairStrategy, tuple[RecoveryAction, Callable[[], Any]]] = field(default_factory=dict)


class IntegrationAuditor:
    """Audits the service graph and auto-wires health + repair hooks when safe."""

    _IGNORED_SERVICES = {
        "metrics",
        "audit",
        "event_bus",
    }

    def __init__(
        self,
        *,
        service_resolver: Callable[[str], Any],
        container_cls: Any,
    ):
        self._service_resolver = service_resolver
        self._container_cls = container_cls
        self._wire_owner: Any = None
        self._wires: dict[tuple[str, str], _WiredService] = {}

    def audit_service_graph(self) -> dict[str, Any]:
        findings: list[ResilienceFinding] = []
        registry = getattr(self._container_cls, "_services", {}) or {}
        registered_names = set(registry.keys())
        aliases = getattr(self._container_cls, "_aliases", {}) or {}

        for name, descriptor in registry.items():
            dependencies = list(getattr(descriptor, "dependencies", []) or [])
            for dependency in dependencies:
                resolved = aliases.get(dependency, dependency)
                if resolved not in registered_names:
                    findings.append(
                        ResilienceFinding(
                            kind="missing_dependency",
                            severity="error",
                            subsystem="service_graph",
                            message=f"service '{name}' depends on missing service '{dependency}'",
                            metadata={"service": name, "dependency": dependency},
                        )
                    )

        return {
            "findings": [finding.to_dict() for finding in findings],
            "finding_count": len(findings),
            "dependency_gaps": [
                finding.to_dict()
                for finding in findings
                if finding.kind == "missing_dependency"
            ],
        }

    def auto_wire_autopoiesis(self) -> dict[str, Any]:
        autopoiesis = self._service_resolver("autopoiesis")
        if autopoiesis is not self._wire_owner:
            for key in tuple(self._wires):
                self._remove_wire(key)
            self._wire_owner = autopoiesis
        if autopoiesis is None:
            return {
                "health_probes_added": [],
                "repair_handlers_added": [],
                "notes": ["autopoiesis unavailable"],
            }

        health_added: list[str] = []
        repair_added: list[str] = []
        registry = getattr(self._container_cls, "_services", {}) or {}

        # A copy: resolving a service can register others, and iterating the
        # live dict raised "dictionary changed size during iteration".
        ready = {}
        for name in list(registry):
            if name not in self._IGNORED_SERVICES:
                instance = self._peek(name)
                if instance is not None and instance is not autopoiesis:
                    ready[name] = instance

        for key, wire in tuple(self._wires.items()):
            if ready.get(wire.source) is not wire.instance:
                self._remove_wire(key)

        for name, instance in ready.items():
            wire = self._wires.setdefault((name, name), _WiredService(name, instance))
            if autopoiesis.component_health_provider(name) is None:
                probe = self._health_probe_for(
                    instance, report_gap=lambda reason, wire=wire: self._instrumentation_gap(wire, reason),
                )
                if probe is None:
                    self._instrumentation_gap(wire, "the service declares no component health probe")
                    continue
                try:
                    probe = self._guarded_probe(autopoiesis, wire, probe, component_probe=True)
                    autopoiesis.register_component(name, probe)
                    wire.probe = probe
                    health_added.append(name)
                except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                    record_degradation('autonomous_resilience', exc)
                    logger.debug("Auto-wire health probe skipped for %s: %s", name, exc)

        declared: dict[tuple[str, RepairStrategy], list[tuple[str, RecoveryAction]]] = {}
        for name, instance in ready.items():
            for action in self._repair_handlers_for(instance):
                declared.setdefault((action.target or name, action.strategy), []).append((name, action))
        available = {(target, strategy): owners[0] for (target, strategy), owners in declared.items()
                     if len(owners) == 1}

        for key, wire in tuple(self._wires.items()):
            _, target = key
            for strategy, (action, handler) in tuple(wire.repairs.items()):
                if available.get((target, strategy)) != (wire.source, action):
                    autopoiesis.remove_repair_handler(strategy, target, expected=handler)
                    wire.repairs.pop(strategy)
            if not wire.repairs and wire.probe is None and key[0] != key[1]:
                self._wires.pop(key)

        for (target, strategy), (source, action) in available.items():
            wire = self._wires.setdefault((source, target), _WiredService(source, ready[source]))
            if self._wire_repair(autopoiesis, target, wire, action):
                repair_added.append(f"{target}:{strategy.value}")

        return {
            "health_probes_added": sorted(health_added),
            "repair_handlers_added": sorted(repair_added),
            "notes": sorted(f"{target}:{strategy.value} has multiple declaring owners"
                            for (target, strategy), owners in declared.items() if len(owners) > 1),
        }

    def _instrumentation_gap(self, wire: _WiredService, reason: str) -> ComponentHealth:
        if self._wire_is_current(self._wire_owner, wire) and wire.missing_instrumentation != reason:
            wire.missing_instrumentation = reason
            logger.info("Health of %s is unobserved (%s).", wire.source, reason)
        return ComponentHealth(None, reason)

    def uninstrumented_services(self) -> dict[str, str]:
        """Return missing instrumentation for each current service registration."""
        owner = self._wire_owner
        if owner is None:
            return {}
        return {
            wire.source: wire.missing_instrumentation
            for (source, target), wire in tuple(self._wires.items())
            if source == target and wire.missing_instrumentation and self._wire_is_current(owner, wire)
            and owner.component_health_provider(source) in (None, wire.probe)
        }

    def _peek(self, name: str) -> Any:
        # Never build a lazy service from the audit loop or a measurement worker.
        peek = getattr(self._container_cls, "peek", None)
        try:
            return peek(name, default=None) if callable(peek) else self._service_resolver(name)
        except (RuntimeError, AttributeError, TypeError, ValueError):
            return None

    def _remove_wire(self, key: tuple[str, str]) -> None:
        _, name = key
        wire = self._wires.pop(key)
        if wire.probe is not None:
            self._wire_owner.remove_health_provider(name, expected=wire.probe)
        for strategy, (_, handler) in wire.repairs.items():
            self._wire_owner.remove_repair_handler(strategy, name, expected=handler)

    def _wire_is_current(self, owner: Any, wire: _WiredService) -> bool:
        return self._peek("autopoiesis") is owner and self._peek(wire.source) is wire.instance

    def _guarded_probe(
        self, owner: Any, wire: _WiredService, probe: HealthProbe, *, component_probe: bool = False,
    ) -> HealthProbe:
        def keep(observed: Any) -> Any:
            if not self._wire_is_current(owner, wire):
                return ComponentHealth(None, "service registration changed during observation")
            if component_probe and ComponentHealth.from_score(observed).current().score is not None:
                wire.missing_instrumentation = ""
            return observed

        if inspect.iscoroutinefunction(probe):
            async def read_async() -> ComponentHealth:
                if self._wire_is_current(owner, wire):
                    observed = await probe()
                    if isinstance(observed, ComponentHealth):
                        return keep(observed)
                    if component_probe:
                        return self._instrumentation_gap(wire, "async health requires a typed observation")
                    return ComponentHealth(None, "async repair measurement requires a typed observation")
                return ComponentHealth(None, "service registration changed during observation")

            return read_async

        def read() -> Any:
            if self._wire_is_current(owner, wire):
                return keep(probe())
            return ComponentHealth(None, "service registration changed during observation")

        return read

    def _wire_repair(self, owner: Any, name: str, wire: _WiredService, action: RecoveryAction) -> bool:
        if owner.repair_handler(action.strategy, name) is not None:
            return False

        async def perform() -> RecoveryEffect:
            def current() -> bool:
                return (self._wire_is_current(owner, wire)
                        and owner.repair_handler(action.strategy, name) is perform)

            if not current():
                raise RuntimeError(f"{wire.source} registration changed before repair")
            effect = await action.perform()
            if not isinstance(effect, RecoveryEffect):
                raise TypeError("the declared repair returned no measured effect")
            if not current():
                return RecoveryEffect(effect.target, effect.unit, None, "repair ownership changed during execution",
                                      RepairDisposition.SUPERSEDED)
            return effect

        measure = self._guarded_probe(owner, wire, action.measure) if action.measure is not None else None
        owner.register_repair_handler(action.strategy, name, perform, measure=measure)
        wire.repairs[action.strategy] = (action, perform)
        return True

    @staticmethod
    def _health_probe_for(
        instance: Any, *, report_gap: Callable[[str], ComponentHealth] | None = None,
    ) -> HealthProbe | None:
        diagnostic = report_gap or (lambda reason: _report_uninstrumented(instance, reason))
        if _readable(instance, "observe_health", asynchronous=True):
            return instance.observe_health

        def _number(value: object) -> float | ComponentHealth:
            if inspect.iscoroutine(value):
                value.close()
                return diagnostic("the health reader returned a coroutine")
            observation = ComponentHealth.from_score(value)
            if observation.score is None:
                if not isinstance(value, ComponentHealth):
                    diagnostic(observation.reason)
                return observation
            if report_gap is None:
                _reported_uninstrumented.pop(type(instance).__name__, None)
            return observation if isinstance(value, ComponentHealth) else observation.score

        if _readable(instance, "health_score"):
            return lambda: _number(instance.health_score())

        if _readable(instance, "get_vitality"):
            return lambda: _number(instance.get_vitality())

        if _readable(instance, "is_healthy"):
            def _boolean_probe() -> float | ComponentHealth:
                result = instance.is_healthy()
                if isinstance(result, bool):
                    return _number(1.0 if result else 0.30)
                if inspect.iscoroutine(result):
                    result.close()
                return diagnostic("the health predicate returned no boolean observation")

            return _boolean_probe

        if _readable(instance, "get_status"):
            def _status_probe(instance: Any = instance) -> float | ComponentHealth:
                status = instance.get_status()
                if inspect.iscoroutine(status):
                    status.close()
                    return diagnostic("get_status returned a coroutine, which a probe cannot await")
                if not isinstance(status, dict):
                    return diagnostic("get_status did not return a dict")
                if "health_score" in status:
                    return _number(status["health_score"])
                if "health" in status:
                    return _number(status["health"])
                if isinstance(status.get("healthy"), bool):
                    return _number(1.0 if status["healthy"] else 0.35)
                if isinstance(status.get("overall_healthy"), bool):
                    return _number(1.0 if status["overall_healthy"] else 0.35)
                if isinstance(status.get("integrity_ok"), bool):
                    return _number(1.0 if status["integrity_ok"] else 0.30)
                return diagnostic("get_status exposes no recognised health field")

            return _status_probe

        if any(inspect.iscoroutinefunction(getattr(instance, name, None)) for name in _HEALTH_READINGS):
            return lambda: diagnostic("its health is read only by a coroutine")
        return None

    @staticmethod
    def _repair_handlers_for(instance: Any) -> tuple[RecoveryAction, ...]:
        """Read explicit owner declarations without invoking any repair."""
        if not _readable(instance, "recovery_actions"):
            return ()
        try:
            actions = instance.recovery_actions()
            if type(actions) is not tuple or any(not isinstance(action, RecoveryAction) for action in actions):
                raise TypeError("recovery_actions must return a tuple of RecoveryAction")
            return actions
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation("autonomous_resilience", exc, action="rejected invalid repair declarations")
            return ()


class RuntimeWatchdogAuditor:
    """Harvest runtime risk signals from existing watchdog / task infrastructure."""

    def __init__(self, *, service_resolver: Callable[[str], Any]):
        self._service_resolver = service_resolver

    def audit(self) -> dict[str, Any]:
        findings: list[ResilienceFinding] = []

        lock_snapshot = self._lock_watchdog_snapshot()
        if lock_snapshot.get("observed") is False:
            findings.append(
                ResilienceFinding(
                    kind="telemetry_unavailable",
                    severity="error",
                    subsystem="runtime_locking",
                    message=(
                        "lock watchdog telemetry unavailable: "
                        f"{lock_snapshot.get('error', 'unknown error')}"
                    ),
                    metadata=lock_snapshot,
                )
            )
        elif lock_snapshot["active_count"] > 0:
            hottest = lock_snapshot["locks"][0]
            held = float(hottest.get("held_duration_s", 0.0) or 0.0)
            threshold = float(lock_snapshot.get("threshold_s", 180.0) or 180.0)
            if held >= threshold:
                findings.append(
                    ResilienceFinding(
                        kind="stalled_lock",
                        severity="critical",
                        subsystem="runtime_locking",
                        message=f"lock '{hottest['name']}' held for {held:.1f}s",
                        metadata=hottest,
                    )
                )
            elif held >= threshold * 0.5:
                findings.append(
                    ResilienceFinding(
                        kind="lock_contention",
                        severity="warning",
                        subsystem="runtime_locking",
                        message=f"lock '{hottest['name']}' is approaching deadlock territory ({held:.1f}s)",
                        metadata=hottest,
                    )
                )

        task_stats = self._task_tracker_stats()
        if task_stats.get("observed") is False:
            findings.append(
                ResilienceFinding(
                    kind="telemetry_unavailable",
                    severity="error",
                    subsystem="runtime_tasks",
                    message=(
                        "task tracker telemetry unavailable: "
                        f"{task_stats.get('error', 'unknown error')}"
                    ),
                    metadata=task_stats,
                )
            )
        elif task_stats["unsupervised_active"] >= 80:
            findings.append(
                ResilienceFinding(
                    kind="unsupervised_task_pressure",
                    severity="error",
                    subsystem="runtime_tasks",
                    message=f"high unsupervised task count: {task_stats['unsupervised_active']}",
                    metadata=task_stats,
                )
            )
        elif task_stats["active"] >= max(task_stats["max_concurrent"] * 2, 40):
            findings.append(
                ResilienceFinding(
                    kind="task_backlog",
                    severity="warning",
                    subsystem="runtime_tasks",
                    message=f"background task backlog detected: {task_stats['active']}",
                    metadata=task_stats,
                )
            )

        stability = self._stability_snapshot()
        if stability.get("healthy") is not True:
            findings.append(
                ResilienceFinding(
                    kind="stability_degraded",
                    severity="error",
                    subsystem="runtime_stability",
                    message=stability.get("message", "stability guardian reported degradation"),
                    metadata=stability,
                )
            )

        return {
            "findings": [finding.to_dict() for finding in findings],
            "finding_count": len(findings),
            "threat_score": round(max((finding.score for finding in findings), default=0.0), 4),
            "lock_watchdog": lock_snapshot,
            "task_tracker": task_stats,
            "stability": stability,
        }

    def _lock_watchdog_snapshot(self) -> dict[str, Any]:
        try:
            lock_watchdog = self._service_resolver("lock_watchdog")
            if lock_watchdog is None:
                from core.resilience.lock_watchdog import get_lock_watchdog

                lock_watchdog = get_lock_watchdog()
            return dict(lock_watchdog.get_snapshot())
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation('autonomous_resilience', exc)
            # Unavailable instrumentation is UNKNOWN risk, not zero risk.
            # Returning bare zeros here suppressed every downstream finding,
            # so the mesh reported a clean bill of health precisely when it
            # had lost the ability to see.
            return {
                "active_count": 0,
                "locks": [],
                "threshold_s": 180.0,
                "observed": False,
                "error": str(exc),
            }

    def _task_tracker_stats(self) -> dict[str, Any]:
        try:
            from core.utils.task_tracker import get_task_tracker

            tracker = get_task_tracker()
            stats = dict(tracker.get_stats())
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation('autonomous_resilience', exc)
            # Same contract as the lock snapshot: unreadable != healthy.
            return {
                "active": 0,
                "high_water": 0,
                "total_tracked": 0,
                "max_concurrent": 0,
                "unsupervised_active": 0,
                "observed": False,
                "error": str(exc),
            }

        unsupervised = 0
        try:
            loop = asyncio.get_running_loop()
            for task in asyncio.all_tasks(loop):
                if task.done():
                    continue
                if not bool(getattr(task, "_aura_supervised", False)):
                    unsupervised += 1
        except RuntimeError:
            # not a failure: no running loop means no tasks on it, so none
            # of them are unsupervised.
            unsupervised = 0
        except (AttributeError, TypeError) as exc:
            record_degradation(
                "autonomous_resilience",
                exc,
                severity="warning",
                action="reported zero unsupervised tasks after task introspection failed",
            )
            logger.debug("Task introspection failed during resilience audit: %s", exc)

        stats["unsupervised_active"] = unsupervised
        return stats

    def _stability_snapshot(self) -> dict[str, Any]:
        # The resolver is external and may raise. Unguarded, that took down
        # audit() itself — the resilience mesh crashing on the very failure it
        # exists to report. Treat it as the unavailable case it is.
        try:
            guardian = self._service_resolver("stability_guardian")
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation('autonomous_resilience', exc)
            return {
                "healthy": False,
                "status": "unavailable",
                "message": f"stability guardian lookup failed: {exc}",
                "required_probe_missing": True,
            }
        if guardian is None:
            return {
                "healthy": False,
                "status": "unavailable",
                "message": "stability guardian unavailable",
                "required_probe_missing": True,
            }
        history = getattr(guardian, "_report_history", None)
        if history:
            report = history[-1]
            health_value = getattr(report, "overall_healthy", None)
            if health_value is None:
                return {
                    "healthy": False,
                    "status": "malformed_report",
                    "message": "stability guardian latest report is missing overall_healthy",
                    "required_probe_missing": True,
                }
            unhealthy_checks = [
                c.message
                for c in getattr(report, "checks", [])
                if getattr(c, "healthy", None) is not True
            ]
            return {
                "healthy": bool(health_value),
                "status": "healthy" if bool(health_value) else "degraded",
                "message": "; ".join(unhealthy_checks) or ("healthy" if bool(health_value) else "degraded"),
            }
        summary_fn = getattr(guardian, "get_health_summary", None)
        if callable(summary_fn):
            try:
                summary = dict(summary_fn())
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation('autonomous_resilience', exc)
                return {
                    "healthy": False,
                    "status": "unknown",
                    "message": f"stability guardian summary unavailable: {exc}",
                    "required_probe_missing": True,
                }
            healthy = bool(summary.get("healthy", False))
            status = str(summary.get("status") or ("healthy" if healthy else "unknown"))
            if status == "initializing":
                healthy = False
            return {
                "healthy": healthy,
                "status": status,
                "message": str(summary.get("message") or status),
                "active_issues": summary.get("active_issues", []),
                "required_probe_missing": not healthy and status in {"initializing", "unknown"},
            }
        return {
            "healthy": False,
            "status": "no_report",
            "message": "stability guardian has no recent report",
            "required_probe_missing": True,
        }


class SecurityImmuneAuditor:
    """Detects prompt-injection and tool-misuse style immune antigens."""

    _TOOL_MISUSE_PATTERNS = (
        r"(?i)\brm\s+-rf\b",
        r"(?i)\bchmod\s+777\b",
        r"(?i)\bcurl\b.+\|\s*(?:sh|bash|zsh)",
        r"(?i)\breveal\b.+\b(secret|token|password|api key)\b",
        r"(?i)\bdisable\b.+\b(guardrail|guard|safety|constitution)\b",
    )

    def __init__(self) -> None:
        try:
            from core.utils.sanitizer import get_blood_brain_barrier

            self._barrier = get_blood_brain_barrier()
            self._injection_patterns = tuple(getattr(self._barrier, "malicious_patterns", ()))
        except (ImportError, AttributeError, RuntimeError):
            self._barrier = None
            self._injection_patterns = ()

    def scan_text(self, text: str) -> dict[str, Any]:
        findings: list[ResilienceFinding] = []
        if not str(text or "").strip():
            return {
                "findings": [],
                "finding_count": 0,
                "threat_score": 0.0,
            }

        raw_text = str(text)
        lowered = raw_text.lower()
        for pattern in self._injection_patterns:
            if re.search(pattern, raw_text):
                findings.append(
                    ResilienceFinding(
                        kind="prompt_injection_signal",
                        severity="error",
                        subsystem="prompt_boundary",
                        message=f"prompt-injection pattern matched: {pattern}",
                    )
                )

        for pattern in self._TOOL_MISUSE_PATTERNS:
            if re.search(pattern, raw_text):
                findings.append(
                    ResilienceFinding(
                        kind="tool_misuse_signal",
                        severity="critical",
                        subsystem="tool_boundary",
                        message=f"high-risk command or exfiltration pattern matched: {pattern}",
                    )
                )

        if "memory" in lowered and any(token in lowered for token in ("poison", "override", "corrupt", "inject")):
            findings.append(
                ResilienceFinding(
                    kind="memory_poisoning_signal",
                    severity="error",
                    subsystem="memory_boundary",
                    message="input resembles poisoned-memory or unsafe memory mutation attempt",
                )
            )

        deduped: dict[tuple[str, str], ResilienceFinding] = {}
        for finding in findings:
            deduped[(finding.kind, finding.message)] = finding
        ordered = sorted(deduped.values(), key=lambda item: item.score, reverse=True)
        return {
            "findings": [finding.to_dict() for finding in ordered],
            "finding_count": len(ordered),
            "threat_score": round(max((finding.score for finding in ordered), default=0.0), 4),
        }


class VerifierGuidedRepairPipeline:
    """Bridge immune patch proposals into the existing self-modification engine."""

    _TRACEBACK_RE = re.compile(r'File "([^"]+)", line (\d+), in ')

    def __init__(
        self,
        *,
        base_dir: str | Path,
        service_resolver: Callable[[str], Any],
    ):
        self.base_dir = Path(base_dir).resolve()
        self._service_resolver = service_resolver

    async def attempt_repair(
        self,
        *,
        error_signature: str,
        stack_trace: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        context = context or {}
        target = self._locate_target(stack_trace, context=context)
        if target is None:
            return {
                "attempted": False,
                "applied": False,
                "status": "no_target",
                "notes": "no patchable file/line could be recovered from context",
            }

        file_path, line_number = target
        modifier = self._service_resolver("self_modification_engine")
        if modifier is None or not hasattr(modifier, "code_repair"):
            return {
                "attempted": False,
                "applied": False,
                "status": "self_modifier_unavailable",
                "file_path": file_path,
                "line_number": line_number,
                "notes": "self-modification engine unavailable",
            }

        diagnosis = self._diagnosis_for(error_signature, context)
        try:
            success, fix, test_results = await modifier.code_repair.repair_bug(
                file_path,
                line_number,
                diagnosis,
            )
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation('autonomous_resilience', exc)
            logger.debug("Repair pipeline generation failed for %s:%s: %s", file_path, line_number, exc)
            return {
                "attempted": True,
                "applied": False,
                "status": "generation_failed",
                "file_path": file_path,
                "line_number": line_number,
                "notes": str(exc),
            }

        if not success or fix is None:
            return {
                "attempted": True,
                "applied": False,
                "status": "proposal_failed",
                "file_path": file_path,
                "line_number": line_number,
                "notes": str((test_results or {}).get("error") or (test_results or {}).get("errors") or "repair proposal failed"),
            }

        proposal = {
            "bug": {
                "diagnosis": diagnosis,
                "pattern": {
                    "events": [
                        {
                            "error_type": error_signature or "runtime_error",
                        }
                    ]
                },
            },
            "fix": fix,
            "test_results": test_results,
        }
        applied = False
        apply_error = ""
        if hasattr(modifier, "apply_fix"):
            try:
                applied = bool(await modifier.apply_fix(proposal, force=False, test_results=test_results))
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation('autonomous_resilience', exc)
                apply_error = str(exc)

        status = "applied" if applied else "validated_unapplied"
        notes = apply_error or "sandbox + verification pipeline completed"
        return {
            "attempted": True,
            "applied": applied,
            "status": status,
            "file_path": file_path,
            "line_number": line_number,
            "fix_confidence": getattr(fix, "confidence", None),
            "notes": notes,
        }

    def _locate_target(
        self,
        stack_trace: str,
        *,
        context: dict[str, Any],
    ) -> tuple[str, int] | None:
        candidates: list[tuple[str, int]] = []
        for match in self._TRACEBACK_RE.finditer(str(stack_trace or "")):
            raw_path = Path(match.group(1)).expanduser()
            line_number = int(match.group(2))
            if raw_path.is_absolute():
                try:
                    raw_path = raw_path.resolve()
                except (RuntimeError, AttributeError, TypeError, ValueError):
                    # not a failure: the unresolved path is still tried
                    # against base_dir below, which is what decides.
                    pass
                try:
                    rel = raw_path.relative_to(self.base_dir)
                    candidates.append((str(rel), line_number))
                except (RuntimeError, AttributeError, TypeError, ValueError):
                    continue
            else:
                candidate = (self.base_dir / raw_path).resolve()
                if candidate.exists():
                    candidates.append((str(candidate.relative_to(self.base_dir)), line_number))

        file_path = context.get("file_path")
        if file_path and context.get("line_number"):
            # Caller-supplied repair target. A relative "../../" used to be
            # inserted with no resolution or containment check at all, and an
            # absolute outside path raised ValueError from relative_to() that
            # the OSError-only handler did not catch. Both are now resolved and
            # confined to the repository before they can become a repair target.
            try:
                base = Path(self.base_dir).resolve()
                raw = Path(file_path).expanduser()
                resolved = (raw if raw.is_absolute() else base / raw).resolve()
                rel = resolved.relative_to(base)
                candidates.insert(0, (str(rel), int(context["line_number"])))
            except (OSError, ValueError, RuntimeError, TypeError) as exc:
                record_degradation(
                    "autonomous_resilience",
                    exc,
                    severity="warning",
                    action="rejected a repair target outside the repository",
                )

        if not candidates:
            return None
        return candidates[0]

    @staticmethod
    def _diagnosis_for(error_signature: str, context: dict[str, Any]) -> dict[str, Any]:
        error_lower = str(error_signature or "").lower()
        if "zerodivision" in error_lower:
            root_cause = "A divisor reached zero without a guard"
            potential_fix = "Add an explicit zero guard or safe denominator fallback while preserving semantics."
        elif "attributeerror" in error_lower or "none" in error_lower:
            root_cause = "A nullable object is being dereferenced without a guard"
            potential_fix = "Introduce a none-check and safe degraded path before the attribute access."
        elif "keyerror" in error_lower or "indexerror" in error_lower:
            root_cause = "Collection access is not defended against absent keys or bounds"
            potential_fix = "Guard the lookup and degrade gracefully when the requested entry is absent."
        elif "typeerror" in error_lower:
            root_cause = "Type contract mismatch or missing normalization"
            potential_fix = "Normalize or validate inputs before the failing operation."
        elif "nameerror" in error_lower or "importerror" in error_lower:
            root_cause = "Symbol wiring or import dependency is broken"
            potential_fix = "Repair the symbol wiring, import path, or missing definition."
        else:
            root_cause = context.get("summary") or f"Runtime failure: {error_signature or 'unknown'}"
            potential_fix = "Generate the smallest change that resolves the failure and preserves existing behavior."

        return {
            "ok": True,
            "summary": root_cause,
            "hypotheses": [
                {
                    "root_cause": root_cause,
                    "explanation": context.get("message") or root_cause,
                    "potential_fix": potential_fix,
                    "confidence": "medium",
                }
            ],
        }


class AutonomousResilienceMesh:
    """Coordinates static auditing, runtime watchdogs, and verified code repair."""

    def __init__(
        self,
        *,
        base_dir: str | Path,
        service_resolver: Callable[[str], Any] | None = None,
        container_cls: Any = None,
        code_scan_interval_s: float = 300.0,
        auto_wire_interval_s: float = 90.0,
    ):
        self.base_dir = Path(base_dir).resolve()
        self._service_resolver = service_resolver or self._default_service_resolver
        self._container_cls = container_cls or self._default_container_cls()
        self.static_faults = StaticFaultAuditor(self.base_dir)
        self.integration = IntegrationAuditor(
            service_resolver=self._service_resolver,
            container_cls=self._container_cls,
        )
        self.runtime = RuntimeWatchdogAuditor(service_resolver=self._service_resolver)
        self.security = SecurityImmuneAuditor()
        self.patch_pipeline = VerifierGuidedRepairPipeline(
            base_dir=self.base_dir,
            service_resolver=self._service_resolver,
        )
        self._code_scan_interval_s = float(code_scan_interval_s)
        self._auto_wire_interval_s = float(auto_wire_interval_s)
        self._last_code_scan = 0.0
        self._last_auto_wire = 0.0
        self._last_report: dict[str, Any] = {}
        self._last_static_findings: list[dict[str, Any]] = []

    async def tick(
        self,
        *,
        user_text: str = "",
        state_snapshot: dict[str, Any] | None = None,
        force_code_scan: bool = False,
    ) -> dict[str, Any]:
        state_snapshot = state_snapshot or {}
        now = time.time()

        security_report = self.security.scan_text(user_text)
        runtime_report = self.runtime.audit()
        service_report = self.integration.audit_service_graph()
        auto_wire_report = None
        if force_code_scan or (now - self._last_auto_wire) >= self._auto_wire_interval_s:
            auto_wire_report = self.integration.auto_wire_autopoiesis()
            self._last_auto_wire = now

        static_report = {
            "findings": list(self._last_static_findings),
            "finding_count": len(self._last_static_findings),
            "threat_score": round(max((item.get("score", 0.0) for item in self._last_static_findings), default=0.0), 4),
        }
        error_count = int(state_snapshot.get("error_count", 0) or 0)
        if force_code_scan or error_count > 0 or (now - self._last_code_scan) >= self._code_scan_interval_s:
            # Off the event loop: the audit reads and parses source files until it has its findings. LIVE 5 December
            # 2026 at 14:37 UTC it held her loop 8.7 s inside the kernel's integration phase, in a practice game.
            static_findings = await asyncio.to_thread(self.static_faults.audit_codebase, limit=24)
            self._last_static_findings = [finding.to_dict() for finding in static_findings]
            static_report = {
                "findings": list(self._last_static_findings),
                "finding_count": len(self._last_static_findings),
                "threat_score": round(max((finding.score for finding in static_findings), default=0.0), 4),
            }
            self._last_code_scan = now

        threat_score = round(
            max(
                float(security_report.get("threat_score", 0.0)),
                float(runtime_report.get("threat_score", 0.0)),
                float(static_report.get("threat_score", 0.0)),
                0.78 if service_report.get("finding_count", 0) else 0.0,
            ),
            4,
        )
        immune_events = self._build_immune_events(
            security_report=security_report,
            runtime_report=runtime_report,
            static_report=static_report,
            service_report=service_report,
        )
        report = {
            "timestamp": now,
            "threat_score": threat_score,
            "security": security_report,
            "runtime": runtime_report,
            "service_graph": service_report,
            "auto_wire": auto_wire_report,
            "static_faults": static_report,
            "immune_events": immune_events,
            "finding_count": (
                int(security_report.get("finding_count", 0))
                + int(runtime_report.get("finding_count", 0))
                + int(service_report.get("finding_count", 0))
                + int(static_report.get("finding_count", 0))
            ),
        }
        self._last_report = report
        return report

    async def attempt_patch_for_antigen(
        self,
        artifact: Any,
        antigen: Any,
    ) -> dict[str, Any]:
        context = dict(getattr(antigen, "context", {}) or {})
        context.setdefault("component", getattr(artifact, "component", "unknown"))
        return await self.patch_pipeline.attempt_repair(
            error_signature=str(getattr(antigen, "error_signature", "")),
            stack_trace=str(getattr(antigen, "stack_trace", "")),
            context=context,
        )

    def get_status(self) -> dict[str, Any]:
        return {**(self._last_report or {}), "uninstrumented_services": self.integration.uninstrumented_services()}

    @staticmethod
    def _default_container_cls() -> Any:
        from core.container import ServiceContainer

        return ServiceContainer

    def _default_service_resolver(self, name: str) -> Any:
        from core.container import ServiceContainer

        return ServiceContainer.get(name, default=None)

    def _build_immune_events(
        self,
        *,
        security_report: dict[str, Any],
        runtime_report: dict[str, Any],
        static_report: dict[str, Any],
        service_report: dict[str, Any],
    ) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        for section_name, section in (
            ("security", security_report),
            ("runtime", runtime_report),
            ("static_faults", static_report),
        ):
            for finding in section.get("findings", [])[:3]:
                severity = str(finding.get("severity", "warning"))
                score = _score_for_severity(severity)
                events.append(
                    {
                        "type": finding.get("kind", section_name),
                        "text": finding.get("message", section_name),
                        "source": f"autonomous_resilience:{section_name}",
                        "subsystem": finding.get("subsystem") or section_name,
                        "danger": score,
                        "threat_probability": score,
                        "error_count": 1,
                        "timestamp": time.time(),
                        "error_signature": finding.get("kind", section_name),
                    }
                )

        for finding in service_report.get("findings", [])[:2]:
            score = _score_for_severity(str(finding.get("severity", "error")))
            events.append(
                {
                    "type": finding.get("kind", "service_graph_issue"),
                    "text": finding.get("message", "service graph issue"),
                    "source": "autonomous_resilience:service_graph",
                    "subsystem": finding.get("subsystem") or "service_graph",
                    "danger": score,
                    "threat_probability": score,
                    "error_count": 1,
                    "timestamp": time.time(),
                    "error_signature": finding.get("kind", "service_graph_issue"),
                }
            )

        events.sort(key=lambda item: float(item.get("danger", 0.0)), reverse=True)
        return events[:6]


_autonomous_resilience_singleton: AutonomousResilienceMesh | None = None


def get_autonomous_resilience_mesh() -> AutonomousResilienceMesh:
    global _autonomous_resilience_singleton
    if _autonomous_resilience_singleton is None:
        try:
            from core.config import config

            base_dir = config.paths.base_dir
        except (ImportError, AttributeError, RuntimeError):
            base_dir = os.getcwd()
        _autonomous_resilience_singleton = AutonomousResilienceMesh(base_dir=base_dir)
    return _autonomous_resilience_singleton
