"""core/ops/hot_reload.py
─────────────────────────
Live code reload engine for Aura's cognitive pipeline.

Reloads Python modules in topological (leaf → root) order so that
code changes take effect without restarting the kernel, MLX workers,
or dropping active state. Preserves:
  • Running event loop & asyncio tasks
  • ServiceContainer registrations (instances stay alive)
  • Active MLX worker processes
  • Loaded model weights in GPU/unified memory
  • Conversation history & episodic memory

Important safety rule:
    The default "all" scope is a curated live-safe union of reload scopes.
    It is intentionally not "every loaded core module", because reloading
    runtime-owned infrastructure such as actor buses, state vault plumbing,
    supervision, or sensory task engines can partially tear down the session
    while leaving the process alive.

Usage:
    POST /api/system/hot-reload          → reload all live-safe scopes
    POST /api/system/hot-reload?scope=X  → reload only scope X
"""
from __future__ import annotations
from core.runtime.errors import record_degradation


import importlib
import inspect
import logging
import os
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger("Aura.HotReload")

# ── Scopes ─────────────────────────────────────────────────────
# Each scope maps to a set of module prefixes that will be reloaded.
# Scopes are intentionally conservative — we never reload the kernel
# itself, the running server, or the ServiceContainer.

RELOAD_SCOPES: Dict[str, List[str]] = {
    "phases": [
        "core.phases.",
    ],
    "skills": [
        "core.skills.",
    ],
    "consciousness": [
        "core.consciousness.",
    ],
    "llm": [
        "core.brain.llm.context_assembler",
        # LIVE DEFECT, 2026-07-26: this read "core.brain.llm.inference_gate",
        # which is not a module and never has been — the gate lives at
        # core.brain.inference_gate. Nothing errored, because an unmatched
        # prefix simply matched nothing, and the UI still reported "Hot-reload
        # complete — N modules refreshed. All changes are live." The prefix
        # audit below now makes a typo like this impossible to serve as
        # success.
        "core.brain.inference_gate",
        "core.brain.llm.model_registry",
    ],
    # The layer that decides what a reply is allowed to be. Pure logic,
    # instantiated or imported per turn, and previously reachable by no scope
    # at all — so a fix to reply reliability could never be hot-loaded.
    "conversation": [
        "core.conversation.",
        "core.brain.epistemic_firewall",
        "core.brain.cognitive_ingress",
    ],
    "affect": [
        "core.affect.",
    ],
    "memory": [
        "core.memory.",
    ],
    "identity": [
        "core.identity",
        "core.will",
    ],
    "resilience": [
        "core.resilience.",
        "core.ops.",
    ],
    "orchestrator_mixins": [
        "core.orchestrator.mixins.",
    ],
    "learning": [
        "core.learning.",
    ],
    "agency": [
        "core.agency.",
    ],
}

# "all" is intentionally a safe union rather than "reload every loaded core
# module". These scopes cover the parts users typically expect to live-refresh
# while leaving runtime-owned infrastructure alone.
LIVE_SAFE_ALL_SCOPES: tuple[str, ...] = (
    "phases",
    "skills",
    "consciousness",
    "llm",
    "conversation",
    "affect",
    "memory",
    "identity",
    "orchestrator_mixins",
    "learning",
    "agency",
)

# Modules that must NEVER be reloaded — reloading them would
# destroy running state or break the process.
PROTECTED_MODULES: Set[str] = {
    "core.container",
    "core.config",
    "core.event_bus",
    "core.identity.live_revision",
    "core.kernel.aura_kernel",
    "core.kernel.kernel_interface",
    "core.service_registration",
    "interface.server",
    "interface.websocket_manager",
    "interface.event_bridge",
    "interface.auth",
    "core.reliability_engine",
    "core.resilience.circuit_breaker",
    "core.resilience.metrics_exporter",
}

# Prefixes that own live subprocesses, transports, background tasks, or other
# non-idempotent runtime state. These can still be changed on disk, but must be
# picked up via a full Aura reboot instead of in-process hot reload.
PROTECTED_PREFIXES: tuple[str, ...] = (
    "core.bus.",
    "core.executive.",
    "core.ops.",
    "core.providers.",
    "core.reaper",
    "core.senses.",
    "core.state.",
    "core.supervisor.",
)


@dataclass
class ReloadResult:
    """Outcome of a single hot-reload operation."""

    scope: str
    reloaded: List[str] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)
    failed: List[Dict[str, str]] = field(default_factory=list)
    # Declared prefixes that matched no loaded module. A scope entry that
    # names a module which does not exist is a configuration defect, and it
    # used to be indistinguishable from a clean reload.
    unmatched_prefixes: List[str] = field(default_factory=list)
    # Modules refused because reloading them would orphan live subclasses.
    # Reported, never silent: a skipped inheritance anchor means the change on
    # disk is NOT live, and the caller has to know that to act on it.
    orphan_risks: List[Dict[str, str]] = field(default_factory=list)
    duration_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return len(self.failed) == 0 and not self.unmatched_prefixes

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "scope": self.scope,
            "reloaded_count": len(self.reloaded),
            "skipped_count": len(self.skipped),
            "failed_count": len(self.failed),
            "reloaded": self.reloaded,
            "skipped": self.skipped,
            "failed": self.failed,
            "unmatched_prefixes": self.unmatched_prefixes,
            "orphan_risks": self.orphan_risks,
            "duration_ms": round(self.duration_ms, 1),
        }


class HotReloader:
    """Live code reload engine.

    Reloads modules matching a scope prefix in reverse-sorted order
    (deepest submodules first) to ensure dependent modules pick up
    changes from their imports.
    """

    def __init__(self, project_root: Optional[str] = None):
        self._project_root = Path(
            project_root
            or os.getenv("AURA_ROOT", "")
            or Path(__file__).resolve().parents[2]
        )
        self._reload_count = 0
        self._last_reload_at = 0.0
        self._last_result: Optional[ReloadResult] = None

    @property
    def last_result(self) -> Optional[ReloadResult]:
        return self._last_result

    def _is_protected(self, module_name: str) -> bool:
        """Check if a module is in the protected set."""
        for protected in PROTECTED_MODULES:
            if module_name == protected or module_name.startswith(protected + "."):
                return True
        for prefix in PROTECTED_PREFIXES:
            if module_name == prefix.rstrip(".") or module_name.startswith(prefix):
                return True
        return False

    @staticmethod
    def _inheritance_anchor_reason(module_name: str) -> str:
        """Why reloading this module would orphan classes that outlive it.

        MEASURED live 2026-08-10. Every desktop task came back:

            CRITICAL SERVICE FAILURE: Subsystem 'capability_engine' failed
            with failure policy 'fail-closed'. Original error: RuntimeError:
            TypeError: implementation does not satisfy canonical BaseSkill

        All 84 skill classes conform statically — the check that failed was
        `issubclass(skill_class, BaseSkill)`, against a BaseSkill that was no
        longer the same object. `importlib.reload` builds NEW class objects and
        rebinds only the reloaded module's namespace; every class that had
        already subclassed the old base keeps pointing at it, so identity
        checks against the new one fail forever. The `skills` scope reloads
        `core.skills.*`, which includes `core.skills.base_skill`, so pressing
        the update button disabled the entire capability engine until restart —
        and the reloader reported ok=true, failed=[].

        The same shape produced `PicklingError: Can't pickle
        <class HierarchicalPhi>: it's not the same object as ...` from the
        consciousness scope in the same session.

        `__subclasses__()` answers this directly and cheaply: a class defined
        here with live subclasses defined elsewhere is an inheritance anchor,
        and reloading it in isolation breaks them.
        """

        module = sys.modules.get(module_name)
        if module is None:
            return ""
        for obj in list(vars(module).values()):
            if not inspect.isclass(obj) or getattr(obj, "__module__", "") != module_name:
                continue
            try:
                subclasses = obj.__subclasses__()
            except TypeError:  # e.g. `type` itself
                continue
            for sub in subclasses:
                sub_module = getattr(sub, "__module__", "")
                if sub_module and sub_module != module_name:
                    return (
                        f"{obj.__name__} is subclassed by "
                        f"{sub_module}.{getattr(sub, '__name__', '?')}"
                    )
        return ""

    @staticmethod
    def _held_by_the_container() -> Dict[str, str]:
        """Why each module that built an instance the service container holds may not be reloaded, by module.

        MEASURED live 6 December 2026: ``HotReload[all]`` reloaded 755 modules at 09:48, and from 09:50 every call
        to ``get_executive_authority`` failed ``isinstance(held, ExecutiveAuthority)``. The container still held the
        instance built from the old class; the name now meant the new one. Each call built a throwaway authority and
        the container refused it, 125 times an error in her log by 9 December, and her decisions ran on objects no
        one kept. Reloading the module bought nothing for that instance either: it keeps the old class's methods.

        The subclass check cannot see this. ``ExecutiveAuthority`` has no subclasses; what outlives the reload is an
        instance, and the service container is where her long-lived instances are held. Read once per reload.
        """

        try:
            from core.container import ServiceContainer

            rows = ServiceContainer.describe_registrations()
        except (ImportError, AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("the container could not say what it holds (%s: %s)", type(exc).__name__, exc)
            return {}
        held: Dict[str, str] = {}
        for row in rows:
            if row.get("implementation_kind") == "instance_class" and row.get("module"):
                held.setdefault(
                    str(row["module"]),
                    f"the service container holds '{row['name']}', a {row.get('implementation')} built from it",
                )
        return held

    def _anchor_reason(self, module_name: str, held: Dict[str, str]) -> str:
        """Why reloading this module would leave something bound to a class it replaces, or "" when nothing is."""
        return self._inheritance_anchor_reason(module_name) or held.get(module_name, "")

    def _unmatched_prefixes(self, scopes: tuple[str, ...] | List[str]) -> List[str]:
        """Declared prefixes that name a module which does not exist.

        A scope entry pointing at a non-module reloads nothing and, until this
        existed, reported the same "ok" as a scope that reloaded correctly.
        Live 2026-07-26: the llm scope had pointed at
        "core.brain.llm.inference_gate" — off by one package, the gate lives at
        core.brain.inference_gate — and the desktop said "All changes are live"
        every time it was pressed.

        A prefix that resolves but simply is not imported yet is NOT a defect;
        lazily imported subsystems are normal. Only unresolvable names count.
        """
        import importlib.util

        unmatched: List[str] = []
        for scope in scopes:
            for prefix in RELOAD_SCOPES.get(scope, []):
                target = prefix.rstrip(".")
                if target in sys.modules:
                    continue
                try:
                    resolvable = importlib.util.find_spec(target) is not None
                except (ImportError, AttributeError, ValueError) as exc:
                    logger.debug(
                        "the reload target did not resolve to a module (%s: %s)",
                        type(exc).__name__,
                        exc,
                    )
                    resolvable = False
                if not resolvable:
                    unmatched.append(f"{scope}:{prefix}")
        return unmatched

    def _collect_modules_for_scope(self, scope: str) -> List[str]:
        """Find all currently-loaded modules matching the given scope."""
        if scope not in RELOAD_SCOPES:
            return []

        prefixes = RELOAD_SCOPES[scope]
        matched: List[str] = []

        for module_name in list(sys.modules.keys()):
            for prefix in prefixes:
                if prefix.endswith("."):
                    # Prefix match (e.g., "core.phases." matches "core.phases.foo")
                    if module_name.startswith(prefix) or module_name == prefix.rstrip("."):
                        matched.append(module_name)
                        break
                else:
                    # Exact match
                    if module_name == prefix:
                        matched.append(module_name)
                        break

        # Sort deepest-first for safe reload order
        matched.sort(key=lambda m: m.count("."), reverse=True)
        return matched

    def _collect_live_safe_all_modules(self) -> List[str]:
        """Collect the curated live-safe union used by the default `all` scope."""
        matched: Set[str] = set()
        for scope in LIVE_SAFE_ALL_SCOPES:
            matched.update(self._collect_modules_for_scope(scope))
        return sorted(
            (name for name in matched if not self._is_protected(name)),
            key=lambda m: m.count("."),
            reverse=True,
        )

    def reload_scope(self, scope: str) -> ReloadResult:
        """Reload all modules in a specific scope."""
        start = time.monotonic()
        result = ReloadResult(scope=scope)

        if scope == "all":
            modules = self._collect_live_safe_all_modules()
            result.unmatched_prefixes = self._unmatched_prefixes(LIVE_SAFE_ALL_SCOPES)
        else:
            modules = self._collect_modules_for_scope(scope)
            result.unmatched_prefixes = self._unmatched_prefixes((scope,))
        if result.unmatched_prefixes:
            logger.error(
                "HotReload[%s]: %d declared prefix(es) matched no loaded "
                "module and reloaded nothing: %s",
                scope,
                len(result.unmatched_prefixes),
                ", ".join(result.unmatched_prefixes),
            )

        if not modules:
            result.duration_ms = (time.monotonic() - start) * 1000
            logger.info("HotReload[%s]: No loaded modules matched.", scope)
            self._last_result = result
            return result

        logger.info(
            "HotReload[%s]: Reloading %d module(s)...",
            scope,
            len(modules),
        )

        held = self._held_by_the_container()
        for module_name in modules:
            if self._is_protected(module_name):
                result.skipped.append(module_name)
                continue

            module = sys.modules.get(module_name)
            if module is None:
                result.skipped.append(module_name)
                continue

            anchor = self._anchor_reason(module_name, held)
            if anchor:
                result.skipped.append(module_name)
                result.orphan_risks.append({"module": module_name, "reason": anchor})
                logger.warning(
                    "HotReload: refusing to reload %s — %s. Reloading it "
                    "would leave that bound to the old class object, and "
                    "identity checks against the new one would fail until "
                    "restart.",
                    module_name,
                    anchor,
                )
                continue

            try:
                importlib.reload(module)
                result.reloaded.append(module_name)
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation('hot_reload', exc)
                tb = traceback.format_exc()
                logger.error(
                    "HotReload: Failed to reload %s: %s",
                    module_name,
                    exc,
                )
                result.failed.append({
                    "module": module_name,
                    "error": str(exc),
                    "traceback": tb[-500:],
                })

        result.duration_ms = (time.monotonic() - start) * 1000
        self._reload_count += 1
        self._last_reload_at = time.time()
        self._last_result = result

        status = "ok" if result.ok else "warning"
        logger.info(
            "%s HotReload[%s]: %d reloaded, %d skipped, %d failed (%.1fms)",
            status,
            scope,
            len(result.reloaded),
            len(result.skipped),
            len(result.failed),
            result.duration_ms,
        )

        return result

    def reload_all(self) -> ReloadResult:
        """Reload all core modules (full refresh)."""
        return self.reload_scope("all")

    def reload_file(self, filepath: str) -> ReloadResult:
        """Reload the module corresponding to a specific file path.

        Useful for IDE integrations or file-watcher hooks.
        """
        start = time.monotonic()
        result = ReloadResult(scope=f"file:{Path(filepath).name}")

        try:
            abs_path = Path(filepath).resolve()
            rel_path = abs_path.relative_to(self._project_root)
        except (ValueError, RuntimeError):
            result.failed.append({
                "module": filepath,
                "error": f"File is not under project root: {self._project_root}",
                "traceback": "",
            })
            result.duration_ms = (time.monotonic() - start) * 1000
            self._last_result = result
            return result

        # Convert path to module name: core/phases/foo.py → core.phases.foo
        parts = list(rel_path.parts)
        if parts and parts[-1].endswith(".py"):
            parts[-1] = parts[-1][:-3]
        if parts and parts[-1] == "__init__":
            parts.pop()
        module_name = ".".join(parts)

        if self._is_protected(module_name):
            result.skipped.append(module_name)
            result.duration_ms = (time.monotonic() - start) * 1000
            self._last_result = result
            return result

        module = sys.modules.get(module_name)
        if module is None:
            result.skipped.append(module_name)
            result.duration_ms = (time.monotonic() - start) * 1000
            self._last_result = result
            return result

        # Same rule as the scope path. Targeting one file by hand is the most
        # likely way to reach a base class deliberately, and it is exactly as
        # destructive: `core/skills/base_skill.py` reloaded alone orphans all
        # 84 skills and fails every capability check until restart.
        anchor = self._anchor_reason(module_name, self._held_by_the_container())
        if anchor:
            result.skipped.append(module_name)
            result.orphan_risks.append({"module": module_name, "reason": anchor})
            logger.warning(
                "HotReload: refusing to reload %s — %s. A restart is "
                "required for this change to take effect.",
                module_name,
                anchor,
            )
            result.duration_ms = (time.monotonic() - start) * 1000
            self._last_result = result
            return result

        try:
            importlib.reload(module)
            result.reloaded.append(module_name)
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation('hot_reload', exc)
            tb = traceback.format_exc()
            result.failed.append({
                "module": module_name,
                "error": str(exc),
                "traceback": tb[-500:],
            })

        result.duration_ms = (time.monotonic() - start) * 1000
        self._reload_count += 1
        self._last_reload_at = time.time()
        self._last_result = result
        return result

    def get_status(self) -> Dict[str, Any]:
        """Return the current state of the hot-reload engine."""
        return {
            "reload_count": self._reload_count,
            "last_reload_at": self._last_reload_at,
            "last_result": self._last_result.to_dict() if self._last_result else None,
            "available_scopes": list(RELOAD_SCOPES.keys()) + ["all"],
            "live_safe_all_scopes": list(LIVE_SAFE_ALL_SCOPES),
            "protected_modules": sorted(PROTECTED_MODULES),
            "protected_prefixes": sorted(PROTECTED_PREFIXES),
        }


# ── Singleton ──────────────────────────────────────────────────

_instance: Optional[HotReloader] = None


def get_hot_reloader() -> HotReloader:
    """Get or create the singleton HotReloader instance."""
    global _instance
    if _instance is None:
        _instance = HotReloader()
    return _instance
