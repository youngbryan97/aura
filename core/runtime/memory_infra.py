"""core/runtime/memory_infra.py — attributed memory dumps.

Clean-room adoption of Chromium's memory-infra: per-component allocator
dumps, ownership edges to resolve double counting, detail levels, and
periodic global dumps.

Aura's open memory problem is documented and unresolved: a four-hour soak
grows ~242MB/h, linearly, and the two candidate explanations (a real leak
versus proof machinery deferring reclamation) could not be separated
because nothing attributes bytes to a component. `psutil` says the process
is bigger. `tracemalloc` says which *allocation site* is bigger, which is
a different and less useful question — a dict that grew is not the same as
knowing which subsystem's cache it belonged to.

memory-infra answers the useful question by inverting the direction:
components declare what they are holding. Then:

* **A global dump is a snapshot of the whole system's attribution**, taken
  on a schedule and on pressure. Cheap at BACKGROUND detail so it can run
  always.
* **The diff between two dumps is the leak report.** "Between 02:00 and
  06:00 the process grew 970MB; the episodic buffer grew 12MB, the probe
  cache grew 940MB" ends the argument in one line. This is the tool that
  was missing.
* **Ownership edges resolve double counting.** Two components that both
  reference one buffer would otherwise each report its size and the total
  would exceed the process. An edge says who owns it; the other side's
  claim is subtracted.
* **Unattributed bytes are reported explicitly.** Process RSS minus the
  sum of dumps is a real number and it is the most important one on the
  page: it is how much of the runtime nobody is accounting for.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

from core.runtime.process_footprint import TaskVMMemory, current_task_vm_memory

logger = logging.getLogger("Aura.MemoryInfra")


class DetailLevel(StrEnum):
    #: Cheap enough to run every minute forever. Totals only.
    BACKGROUND = "background"
    #: Per-subsystem breakdown. Suitable on pressure.
    LIGHT = "light"
    #: Everything, including per-entry detail. Explicitly requested only.
    DETAILED = "detailed"


_LEVEL_ORDER = {DetailLevel.BACKGROUND: 0, DetailLevel.LIGHT: 1, DetailLevel.DETAILED: 2}


@dataclass
class AllocatorDump:
    """One component's claim about what it is holding."""

    name: str
    size_bytes: int
    object_count: int = 0
    detail: dict[str, Any] = field(default_factory=dict)
    included_in: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "size_bytes": self.size_bytes,
            "size_mb": round(self.size_bytes / 1e6, 3),
            "object_count": self.object_count,
            "detail": dict(self.detail),
        }


@dataclass(frozen=True)
class OwnershipEdge:
    """``owner`` is charged for the bytes; ``target``'s claim is discounted."""

    owner: str
    target: str
    importance: int = 1


ProviderFn = Callable[[DetailLevel], "AllocatorDump | list[AllocatorDump] | int | None"]


@dataclass
class _Provider:
    name: str
    fn: ProviderFn
    min_level: DetailLevel
    owner: str
    failures: int = 0


@dataclass
class GlobalDump:
    at: float
    level: DetailLevel
    dumps: dict[str, AllocatorDump]
    process_rss_bytes: int
    edges: tuple[OwnershipEdge, ...] = ()
    process_footprint_bytes: int | None = None
    task_vm: TaskVMMemory | None = None

    @property
    def process_accounted_bytes(self) -> int:
        return self.process_footprint_bytes if self.process_footprint_bytes is not None else self.process_rss_bytes

    @property
    def attributed_bytes(self) -> int:
        """Sum of claims, with owned duplicates removed."""
        discounted = {edge.target for edge in self.edges if edge.owner in self.dumps}
        return sum(
            dump.size_bytes for name, dump in self.dumps.items() if name not in discounted
        )

    @property
    def unattributed_bytes(self) -> int:
        return max(0, self.process_accounted_bytes - self.attributed_bytes)

    def to_dict(self) -> dict[str, Any]:
        attributed = self.attributed_bytes
        return {
            "at": self.at,
            "level": str(self.level),
            "process_rss_mb": round(self.process_rss_bytes / 1e6, 2),
            "process_footprint_mb": (round(self.process_footprint_bytes / 1e6, 2)
                                     if self.process_footprint_bytes is not None else None),
            "task_vm_bytes": asdict(self.task_vm) if self.task_vm is not None else None,
            "attributed_mb": round(attributed / 1e6, 2),
            "unattributed_mb": round(self.unattributed_bytes / 1e6, 2),
            "attributed_fraction": (
                round(attributed / self.process_accounted_bytes, 4)
                if self.process_accounted_bytes
                else 0.0
            ),
            "components": {
                name: dump.to_dict()
                for name, dump in sorted(
                    self.dumps.items(), key=lambda kv: -kv[1].size_bytes
                )
            },
            "edges": [
                {"owner": e.owner, "target": e.target, "importance": e.importance}
                for e in self.edges
            ],
        }


@dataclass
class DumpDiff:
    """The leak report: who grew between two dumps."""

    earlier_at: float
    later_at: float
    process_growth_bytes: int
    growth_by_component: dict[str, int]
    unattributed_growth_bytes: int
    process_basis: str = "resident_set"
    unavailable_components: tuple[str, ...] = ()
    included_components: tuple[str, ...] = ()
    task_vm_growth_bytes: dict[str, int] | None = None

    @property
    def elapsed_s(self) -> float:
        return max(1e-9, self.later_at - self.earlier_at)

    @property
    def rate_mb_per_hour(self) -> float:
        return (self.process_growth_bytes / 1e6) / (self.elapsed_s / 3600.0)

    def top_growers(self, limit: int = 5) -> list[tuple[str, int]]:
        independent = [(name, growth) for name, growth in self.growth_by_component.items()
                       if name not in self.included_components]
        return sorted(independent, key=lambda row: -row[1])[:limit]

    def to_dict(self) -> dict[str, Any]:
        return {
            "elapsed_s": round(self.elapsed_s, 1),
            "process_growth_mb": round(self.process_growth_bytes / 1e6, 2),
            "process_basis": self.process_basis,
            "task_vm_growth_bytes": self.task_vm_growth_bytes,
            "unavailable_components": list(self.unavailable_components),
            "included_components": list(self.included_components),
            "rate_mb_per_hour": round(self.rate_mb_per_hour, 2),
            "unattributed_growth_mb": round(self.unattributed_growth_bytes / 1e6, 2),
            "top_growers": [
                {"component": name, "growth_mb": round(delta / 1e6, 3)}
                for name, delta in self.top_growers(8)
            ],
        }

    @property
    def component_growth_bytes(self) -> int:
        """Total growth across components that grew."""
        return sum(delta for name, delta in self.growth_by_component.items()
                   if delta > 0 and name not in self.included_components)

    def narrative(self) -> str:
        """Explain measured growth and gaps over the actual sample interval."""
        window = f"{self.elapsed_s / 60:.0f}m"
        top = [(name, delta) for name, delta in self.top_growers(3) if delta > 0]
        details = ", ".join(f"{name} +{delta / 1e6:.1f}MB" for name, delta in top)
        details = details or "no comparable component showed growth"
        if self.unavailable_components:
            details += f"; {len(self.unavailable_components)} component readings could not be compared"
        if self.process_growth_bytes == 0 and not top and not self.unavailable_components:
            report = f"no growth observed over {window}"
        else:
            report = (f"process change {self.process_growth_bytes / 1e6:+.0f}MB over {window} "
                      f"({self.rate_mb_per_hour:+.0f}MB/h): {details}. "
                      f"Estimated growth outside the comparable components {self.unattributed_growth_bytes / 1e6:+.0f}MB")
        if self.task_vm_growth_bytes is None:
            return report
        changed = ", ".join(
            f"{name} {delta / 1e6:+.1f}MB" for name, delta in self.task_vm_growth_bytes.items() if delta
        )
        return f"{report}. OS VM counters report {changed or 'no change'}."



class MemoryInfra:
    def __init__(self, *, history: int = 64) -> None:
        self._lock = threading.Lock()
        self._providers: dict[str, _Provider] = {}
        self._edges: list[OwnershipEdge] = []
        self._history: list[GlobalDump] = []
        self._history_limit = history
        self.dumps_taken = 0

    # ── registration ──────────────────────────────────────────────────
    def register(
        self,
        name: str,
        fn: ProviderFn,
        *,
        owner: str = "unknown",
        min_level: DetailLevel = DetailLevel.BACKGROUND,
    ) -> None:
        """Declare what a component is holding.

        The provider receives the detail level and returns an
        :class:`AllocatorDump`, a list of them, or a plain byte count.
        """
        with self._lock:
            self._providers[name] = _Provider(
                name=name, fn=fn, min_level=min_level, owner=owner
            )

    def unregister(self, name: str) -> None:
        with self._lock:
            self._providers.pop(name, None)

    def add_ownership_edge(self, owner: str, target: str, *, importance: int = 1) -> None:
        """Two components claiming one buffer would double-count it."""
        with self._lock:
            self._edges = [
                e for e in self._edges if not (e.owner == owner and e.target == target)
            ]
            self._edges.append(OwnershipEdge(owner=owner, target=target, importance=importance))

    def providers(self) -> list[str]:
        with self._lock:
            return sorted(self._providers)

    # ── dumping ───────────────────────────────────────────────────────
    def dump(self, level: DetailLevel = DetailLevel.BACKGROUND) -> GlobalDump:
        with self._lock:
            providers = [
                p for p in self._providers.values() if _LEVEL_ORDER[level] >= _LEVEL_ORDER[p.min_level]
            ]
            edges = tuple(self._edges)

        dumps: dict[str, AllocatorDump] = {}
        for provider in providers:
            try:
                outcome = provider.fn(level)
            except Exception:  # noqa: BLE001 — one broken provider must not blind the rest
                provider.failures += 1
                logger.debug("memory provider %s failed", provider.name, exc_info=True)
                continue
            for dump in _coerce_dumps(provider.name, outcome):
                dumps[dump.name] = dump

        global_dump = GlobalDump(
            at=time.time(),
            level=level,
            dumps=dumps,
            process_rss_bytes=_process_rss_bytes(),
            edges=(*edges, *(OwnershipEdge(dump.included_in, name)
                             for name, dump in dumps.items() if dump.included_in and dump.included_in != name)),
            process_footprint_bytes=_process_footprint_bytes(),
            task_vm=current_task_vm_memory(),
        )
        with self._lock:
            self._history.append(global_dump)
            if len(self._history) > self._history_limit:
                del self._history[: -self._history_limit]
            self.dumps_taken += 1
        return global_dump

    def diff(self, earlier: GlobalDump, later: GlobalDump) -> DumpDiff:
        def owners(dump: GlobalDump, name: str) -> frozenset[str]:
            return frozenset(edge.owner for edge in dump.edges if edge.target == name and edge.owner in dump.dumps)

        shared = earlier.dumps.keys() & later.dumps.keys()
        earlier_owners = {name: owners(earlier, name) for name in shared}
        later_owners = {name: owners(later, name) for name in shared}
        changed = {name for name in shared if earlier_owners[name] != later_owners[name]}
        comparable = shared - changed
        growth = {name: later.dumps[name].size_bytes - earlier.dumps[name].size_bytes for name in sorted(comparable)}
        included = tuple(sorted(name for name in comparable if earlier_owners[name]))
        accounted_growth = sum(delta for name, delta in growth.items() if name not in included)
        use_footprint = earlier.process_footprint_bytes is not None and later.process_footprint_bytes is not None
        before = earlier.process_accounted_bytes if use_footprint else earlier.process_rss_bytes
        after = later.process_accounted_bytes if use_footprint else later.process_rss_bytes
        return DumpDiff(
            earlier_at=earlier.at,
            later_at=later.at,
            process_growth_bytes=after - before,
            growth_by_component=growth,
            unattributed_growth_bytes=(after - before) - accounted_growth,
            process_basis="physical_footprint" if use_footprint else "resident_set",
            unavailable_components=tuple(sorted((earlier.dumps.keys() ^ later.dumps.keys()) | changed)),
            included_components=included,
            task_vm_growth_bytes=(later.task_vm.difference(earlier.task_vm)
                                  if earlier.task_vm is not None and later.task_vm is not None else None),
        )

    def diff_since(self, seconds: float) -> DumpDiff | None:
        """Compare two observations within the requested interval and on one basis."""
        now = time.time()
        with self._lock:
            history = sorted((dump for dump in self._history if now - seconds <= dump.at <= now),
                             key=lambda dump: dump.at)
        if len(history) < 2 or history[0].at >= history[-1].at:
            return None
        earlier, later = history[0], history[-1]
        if ((earlier.process_footprint_bytes is None or later.process_footprint_bytes is None)
                and min(earlier.process_rss_bytes, later.process_rss_bytes) <= 0):
            return None
        return self.diff(earlier, later)

    def leak_report(self, *, window_s: float = 3600.0) -> dict[str, Any]:
        """The answer to 'what is growing', in one call."""
        diff = self.diff_since(window_s)
        if diff is None:
            return {"available": False, "reason": "need at least two dumps in the window"}
        return {
            "available": True,
            "narrative": diff.narrative(),
            **diff.to_dict(),
        }

    def report(self) -> dict[str, Any]:
        with self._lock:
            history = list(self._history)
            providers = {
                p.name: {"owner": p.owner, "min_level": str(p.min_level), "failures": p.failures}
                for p in self._providers.values()
            }
        latest = history[-1] if history else None
        return {
            "providers": providers,
            "dumps_taken": self.dumps_taken,
            "retained_dumps": len(history),
            "latest": latest.to_dict() if latest else None,
            "leak_report": self.leak_report(),
        }

    def reset_for_test(self) -> None:
        with self._lock:
            self._providers.clear()
            self._edges.clear()
            self._history.clear()
            self.dumps_taken = 0


def _coerce_dumps(name: str, outcome: Any) -> list[AllocatorDump]:
    if outcome is None:
        return []
    if isinstance(outcome, AllocatorDump):
        return [outcome if outcome.name else AllocatorDump(name, outcome.size_bytes)]
    if isinstance(outcome, list):
        return [d for d in outcome if isinstance(d, AllocatorDump)]
    if isinstance(outcome, (int, float)):
        return [AllocatorDump(name=name, size_bytes=int(outcome))]
    return []


def _process_rss_bytes() -> int:
    try:
        from core.runtime.resource_observation import get_resource_observer

        # Own RSS only: the default observation adds a full process-table
        # scan whose result this function discards.
        return int(
            get_resource_observer().memory(include_process_tree=False).process_rss_bytes
            or 0
        )
    except Exception:  # noqa: BLE001
        logger.debug("process RSS probe failed", exc_info=True)
        return 0


def _process_footprint_bytes() -> int | None:
    from core.runtime.process_footprint import darwin_phys_footprint_bytes

    return darwin_phys_footprint_bytes(os.getpid(), fallback_to_resident=False) or None


_INFRA = MemoryInfra()


def get_memory_infra() -> MemoryInfra:
    return _INFRA


def register_provider(
    name: str,
    fn: ProviderFn,
    *,
    owner: str = "unknown",
    min_level: DetailLevel = DetailLevel.BACKGROUND,
) -> None:
    _INFRA.register(name, fn, owner=owner, min_level=min_level)


def register_sized_container(
    name: str,
    container: Any,
    *,
    owner: str = "unknown",
    bytes_per_entry: int = 512,
) -> None:
    """Attribute a plain cache or buffer without instrumenting it.

    An estimate that is attributed beats an exact number that is not: the
    diff between two dumps is what finds the leak, and a consistent
    estimate diffs correctly.
    """

    def provider(_level: DetailLevel) -> AllocatorDump:
        try:
            count = len(container)
        # not a failure: a container with no length is attributed at zero
        # entries, and the docstring above says an attributed estimate is
        # the point.
        except (TypeError, AttributeError):
            count = 0
        return AllocatorDump(
            name=name,
            size_bytes=count * bytes_per_entry,
            object_count=count,
            detail={"estimated": True, "bytes_per_entry": bytes_per_entry},
        )

    register_provider(name, provider, owner=owner)


def install_runtime_providers() -> list[str]:
    """Register the providers that say what each discipline is holding.

    The providers live in `core/runtime/memory_providers.py`; this stays as
    the name every caller and test already uses.
    """
    from core.runtime.memory_providers import install_runtime_providers as install

    return install()


def memory_infra_report() -> dict[str, Any]:
    return _INFRA.report()


def reset_memory_infra_for_test() -> None:
    _INFRA.reset_for_test()


__all__ = [
    "AllocatorDump",
    "DetailLevel",
    "DumpDiff",
    "GlobalDump",
    "MemoryInfra",
    "OwnershipEdge",
    "get_memory_infra",
    "install_runtime_providers",
    "memory_infra_report",
    "register_provider",
    "register_sized_container",
    "reset_memory_infra_for_test",
]
