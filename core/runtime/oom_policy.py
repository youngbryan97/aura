"""core/runtime/oom_policy.py — badness scoring and victim selection.

Clean-room adoption of the Linux kernel OOM killer's *policy*, not its
mechanism.

The kernel's insight is that under memory exhaustion, dying is not the
worst outcome — dying **arbitrarily** is. So it does not kill whatever
allocated last. It scores every candidate by `oom_badness()`:
proportional footprint, adjusted by a per-process `oom_score_adj` that
policy sets ahead of time, with `OOM_SCORE_ADJ_MIN` marking processes that
must never be chosen. Then it kills the single best victim, logs the full
scoring table, and lets the machine live.

Aura has been on the wrong side of this twice in the recorded history: an
endurance run that reached 35GB and was SIGKILLed whole, and a duplicate
32B load that doubled memory and took the wedged runtime with it. In both
cases the host chose the victim, and the host's choice is always "the
biggest process", which is always the runtime itself. Choosing first, and
choosing a *part*, is strictly better than being chosen.

What this module provides:

* A registry of sheddable organs with declared `oom_score_adj` and a
  footprint provider.
* Badness scoring identical in shape to the kernel's: proportional
  footprint in thousandths, plus the adjustment, with an immune floor.
* Victim selection and staged shedding until a free-memory target is met.
* A permanent, append-only shed log — the kernel prints its scoring table
  before it kills, and being able to answer "why *that* organ" six hours
  later is the whole value.
* An honest terminal path: when nothing sheddable remains and pressure is
  still critical, this asks for a controlled restart rather than waiting
  to be SIGKILLed. A restart that saves state beats a kill that does not.

Registration is declarative and happens at organ construction, so the
policy table is complete before the pressure arrives — deciding who dies
during an emergency is how you get the wrong answer.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from core.runtime.lockdep import checked_lock
from core.runtime.taint import TaintFlag, taint

logger = logging.getLogger("Aura.OOM")

#: Kernel constants, same meaning.
OOM_SCORE_ADJ_MIN = -1000
OOM_SCORE_ADJ_MAX = 1000

#: Badness is reported in thousandths of available memory, like the kernel.
BADNESS_SCALE = 1000


@dataclass(frozen=True)
class OrganPolicy:
    """One registered candidate."""

    name: str
    oom_score_adj: int
    #: Returns the organ's current footprint in bytes, best effort.
    footprint: Callable[[], int | None] | None
    #: Returns bytes released, or None when the release is unobserved.
    shed: Callable[[], int | None] | None
    #: Human sentence for the shed log and the incident narrator.
    rationale: str
    #: True when the organ can be brought back after shedding.
    recoverable: bool
    #: Only used to rank a candidate when an actual footprint is unavailable.
    nominal_bytes: int = 0

    @property
    def immune(self) -> bool:
        return self.oom_score_adj <= OOM_SCORE_ADJ_MIN


@dataclass
class ShedEvent:
    at: float
    victim: str
    badness: int
    freed_bytes: int | None
    reason: str
    table: list[dict[str, Any]] = field(default_factory=list)

    @property
    def reclaimed(self) -> bool:
        return self.freed_bytes is not None and self.freed_bytes > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "at": self.at,
            "victim": self.victim,
            "badness": self.badness,
            "freed_bytes": self.freed_bytes,
            "reclaimed": self.reclaimed,
            "reason": self.reason,
            "table": self.table,
        }


class OomPolicy:
    """The registry, the scoring, and the shed ladder."""

    def __init__(self) -> None:
        self._lock = checked_lock("runtime.oom_policy.state", reentrant=True)
        self._pass_active = False
        self._organs: dict[str, OrganPolicy] = {}
        self._events: list[ShedEvent] = []
        self._restart_requested = False

    # ── registration ──────────────────────────────────────────────────
    def register(
        self,
        name: str,
        *,
        oom_score_adj: int = 0,
        footprint: Callable[[], int | None] | None = None,
        shed: Callable[[], int | None] | None = None,
        rationale: str = "",
        recoverable: bool = True,
        nominal_bytes: int = 0,
    ) -> OrganPolicy:
        """Declare an organ's position in the shed order.

        ``oom_score_adj`` follows the kernel's convention exactly:
        ``-1000`` is immune, ``0`` is neutral, positive values volunteer.
        Give the load-bearing organs (the Will, the flight recorder, the
        health surface, the shutdown coordinator) ``-1000``; give
        speculative background work large positives.
        """
        adj = max(OOM_SCORE_ADJ_MIN, min(OOM_SCORE_ADJ_MAX, int(oom_score_adj)))
        policy = OrganPolicy(
            name=name,
            oom_score_adj=adj,
            footprint=footprint,
            shed=shed,
            rationale=rationale or f"{name} registered without a stated rationale",
            recoverable=recoverable,
            nominal_bytes=max(0, int(nominal_bytes)),
        )
        with self._lock:
            self._organs[name] = policy
        return policy

    def unregister(self, name: str) -> None:
        with self._lock:
            self._organs.pop(name, None)

    # ── scoring ───────────────────────────────────────────────────────
    @staticmethod
    def _observe_footprint(policy: OrganPolicy) -> int | None:
        if policy.footprint is None:
            return None
        try:
            observed = policy.footprint()
        except Exception:  # noqa: BLE001 — a broken probe must not block shedding
            logger.debug("footprint probe failed for %s", policy.name, exc_info=True)
            return None
        return observed if type(observed) is int and observed >= 0 else None

    def badness(
        self, policy: OrganPolicy, total_bytes: int, *, footprint_bytes: int | None = None
    ) -> int:
        """Proportional footprint in thousandths, plus the adjustment.

        Matches the kernel's shape: an organ holding half of memory scores
        500 before adjustment, so an ``oom_score_adj`` of +500 makes a
        quarter-sized organ tie with it — which is what "volunteer twice
        as readily" should mean.
        """
        if policy.immune:
            return OOM_SCORE_ADJ_MIN
        if total_bytes <= 0:
            return policy.oom_score_adj
        footprint = self._observe_footprint(policy) if footprint_bytes is None else footprint_bytes
        if footprint is None:
            footprint = policy.nominal_bytes
        share = footprint / float(total_bytes)
        return int(round(share * BADNESS_SCALE)) + policy.oom_score_adj

    def scoring_table(self, total_bytes: int | None = None) -> list[dict[str, Any]]:
        """The current scoring table, highest badness first."""
        total = total_bytes if total_bytes is not None else _total_memory_bytes()
        return [row for _, row in self._scored_organs(total)]

    def _scored_organs(self, total: int) -> list[tuple[OrganPolicy, dict[str, Any]]]:
        """Observe each footprint once and discard registrations changed during the read."""
        with self._lock:
            organs = list(self._organs.values())
        rows = []
        for p in organs:
            footprint = self._observe_footprint(p)
            ranked_bytes = p.nominal_bytes if footprint is None else footprint
            rows.append((p, {
                "organ": p.name,
                "badness": self.badness(p, total, footprint_bytes=ranked_bytes),
                "footprint_bytes": footprint,
                "ranked_bytes": ranked_bytes,
                "oom_score_adj": p.oom_score_adj,
                "sheddable": p.shed is not None,
                "immune": p.immune,
                "recoverable": p.recoverable,
                "rationale": p.rationale,
            }))
        with self._lock:
            current = [(organ, row) for organ, row in rows if self._organs.get(organ.name) is organ]
        current.sort(key=lambda observation: (-observation[1]["badness"], observation[0].name))
        return current

    @staticmethod
    def _scored_victim(
        observations: Iterable[tuple[OrganPolicy, dict[str, Any]]], attempted: frozenset[str] | set[str],
    ) -> tuple[OrganPolicy, dict[str, Any]] | None:
        candidates = ((organ, row) for organ, row in observations
                      if organ.shed is not None and not organ.immune and organ.name not in attempted)
        return max(candidates, key=lambda observation: (observation[1]["badness"], observation[0].name), default=None)

    def select_victim(
        self, total_bytes: int | None = None, *, attempted: Iterable[str] = (),
    ) -> OrganPolicy | None:
        """Highest badness among organs that can actually be shed."""
        total = total_bytes if total_bytes is not None else _total_memory_bytes()
        choice = self._scored_victim(self._scored_organs(total), frozenset(attempted))
        return choice[0] if choice is not None else None

    # ── shedding ──────────────────────────────────────────────────────
    def _measure_shed(self, victim: OrganPolicy, before: int | None) -> int | None:
        if victim.shed is None:
            return None
        try:
            released = victim.shed()
        except Exception as exc:  # noqa: BLE001 — organ callbacks are external boundaries
            logger.error("OOM shed of %s failed: %s", victim.name, exc)
            return None
        if type(released) is not int or released < 0:
            return None
        if released > 0:
            return released
        after = self._observe_footprint(victim)
        return max(0, before - after) if before is not None and after is not None else None

    def shed_until(
        self,
        *,
        target_free_bytes: int,
        free_bytes_now: Callable[[], int | None],
        reason: str,
        max_victims: int = 4,
    ) -> list[ShedEvent]:
        """Shed the best victims, in order, until the target is met.

        Each shed requires a current measurement below the target. Each
        attempt carries the scoring table that justified it.
        """
        # The sentinel and the governor can observe the same pressure. One
        # pass owns reclaim; the other can observe the resulting headroom.
        with self._lock:
            if self._pass_active:
                return []
            self._pass_active = True
        try:
            return self._shed_pass(
                target_free_bytes=target_free_bytes, free_bytes_now=free_bytes_now,
                reason=reason, max_victims=max_victims,
            )
        finally:
            with self._lock:
                self._pass_active = False

    def _shed_pass(
        self, *, target_free_bytes: int, free_bytes_now: Callable[[], int | None],
        reason: str, max_victims: int,
    ) -> list[ShedEvent]:
        events: list[ShedEvent] = []
        attempted: set[str] = set()
        total = _total_memory_bytes()
        for _ in range(max_victims):
            try:
                free_bytes = free_bytes_now()
            except Exception:  # noqa: BLE001 — resource observation boundary
                logger.debug("free-memory probe failed during reclaim", exc_info=True)
                break
            if type(free_bytes) is not int or free_bytes < 0:
                logger.debug("reclaim paused without a current free-memory measurement")
                break
            if free_bytes >= target_free_bytes:
                break
            observations = self._scored_organs(total)
            choice = self._scored_victim(observations, attempted)
            if choice is None:
                break
            victim, row = choice
            badness = row["badness"]
            freed = self._measure_shed(victim, row["footprint_bytes"])

            event = ShedEvent(
                at=time.time(),
                victim=victim.name,
                badness=badness,
                freed_bytes=freed,
                reason=reason,
                table=[entry for _, entry in observations],
            )
            events.append(event)
            with self._lock:
                self._events.append(event)
                if len(self._events) > 256:
                    del self._events[:-256]
            if freed is not None and freed > 0:
                logger.warning(
                    "OOM shed: %s (badness=%d) freed %.1fMB — %s",
                    victim.name, badness, freed / 1e6, reason,
                )
                taint(
                    TaintFlag.OOM_SHED,
                    f"shed {victim.name} (badness={badness}) under: {reason}",
                    subsystem="oom_policy",
                )
            else:
                attempted.add(victim.name)
                logger.info("OOM reclaim attempt: %s released_bytes=%s — %s", victim.name, freed, reason)
            _append_shed_log(event)
        return events

    def no_victim_available(self, *, attempts: Iterable[ShedEvent] = ()) -> bool:
        """Know whether this pressure check still has a candidate to try."""
        attempted = {event.victim for event in attempts if not event.reclaimed}
        with self._lock:
            return not self._pass_active and not any(
                organ.shed is not None and not organ.immune and organ.name not in attempted
                for organ in self._organs.values()
            )

    def request_controlled_restart(self, reason: str) -> bool:
        """Terminal path: nothing left to shed and pressure is still critical.

        Being SIGKILLed loses the episodic buffer, the flight-recorder
        tail, and any in-flight turn. A controlled restart does not.
        Returns True if a restart was requested (idempotent per process).
        """
        with self._lock:
            if self._restart_requested:
                return False
            self._restart_requested = True

        logger.critical(
            "OOM terminal: nothing sheddable remains — requesting controlled "
            "restart rather than waiting to be killed. reason=%s",
            reason,
        )
        taint(TaintFlag.OOM_SHED, f"terminal OOM, controlled restart: {reason}", subsystem="oom_policy")
        requested = False
        try:
            from core.runtime.shutdown_coordinator import request_shutdown

            # A clean shutdown runs the persistence phase and lets the
            # keepalive supervisor relaunch; SIGKILL does neither.
            request_shutdown(reason=f"oom_terminal: {reason}")
            requested = True
        except Exception:  # noqa: BLE001 — terminal recovery checks every available channel
            logger.debug("controlled shutdown channel unavailable", exc_info=True)
        try:
            from core.runtime.errors import record_degradation

            record_degradation(
                "oom_policy",
                MemoryError(reason),
                severity="critical",
                action=(
                    "requested controlled restart"
                    if requested
                    else "no restart channel available; recorded terminal OOM"
                ),
            )
        except Exception:  # noqa: BLE001 — terminal evidence cannot block recovery
            logger.debug("terminal OOM degradation record failed", exc_info=True)
        return True

    def events(self) -> list[ShedEvent]:
        with self._lock:
            return list(self._events)

    def report(self) -> dict[str, Any]:
        total = _total_memory_bytes()
        observations = self._scored_organs(total)
        table = [row for _, row in observations]
        choice = self._scored_victim(observations, frozenset())
        with self._lock:
            events = [e.to_dict() for e in self._events[-16:]]
            registered = len(self._organs)
        return {
            "total_memory_bytes": total,
            "registered_organs": registered,
            "sheddable_organs": sum(1 for r in table if r["sheddable"]),
            "immune_organs": [r["organ"] for r in table if r["immune"]],
            "next_victim": choice[0].name if choice is not None else None,
            "scoring_table": table,
            "recent_sheds": events,
            "restart_requested": self._restart_requested,
        }

    def reset_for_test(self) -> None:
        with self._lock:
            self._organs.clear()
            self._events.clear()
            self._restart_requested = False


def _total_memory_bytes() -> int:
    try:
        from core.runtime.resource_psutil import virtual_memory

        return int(getattr(virtual_memory(), "total", 0) or 0)
    except Exception:  # noqa: BLE001 — scoring degrades to adjustment-only
        logger.debug("virtual_memory unavailable for OOM scoring", exc_info=True)
        return 0


def _append_shed_log(event: ShedEvent) -> None:
    """Append-only shed log. Governed write; never blocks the shed path."""
    try:
        from core.config import config
        from core.governance_context import local_internal_governed_scope
        from core.runtime.file_write_gateway import append_text_behind

        path = config.paths.data_dir / "error_logs" / "memory" / "oom_shed_log.jsonl"
        line = json.dumps(event.to_dict(), separators=(",", ":")) + "\n"
        with local_internal_governed_scope("oom_policy.shed_log"):
            # Behind the loop: the metabolic coordinator's coroutine sheds,
            # and the fsync ran on the event loop (day run, 3 November).
            append_text_behind(path, line, source="oom_policy")
    except Exception:  # noqa: BLE001 — the log is evidence, not a dependency
        logger.debug("OOM shed log append failed", exc_info=True)


_POLICY = OomPolicy()


def get_oom_policy() -> OomPolicy:
    return _POLICY


def offer_organ(name: str, instance: Any) -> bool:
    """Register a service as a shed candidate if it can be shed.

    Discovery used to be a single sweep of the already-instantiated
    services, run in boot wave one. Almost nothing is instantiated in wave
    one — that is what wave one is — so the sweep saw an empty container
    and the ladder it built had no rungs. Anything constructed later, which
    is everything, was never offered at all.

    So the offer happens where an organ becomes real, and the shed order
    fills as the runtime does. Registering is idempotent by name.
    """

    shed = getattr(instance, "shed_memory", None)
    if not callable(shed):
        return False
    footprint = getattr(instance, "memory_footprint_bytes", None)
    register_organ(
        str(name),
        oom_score_adj=int(getattr(instance, "oom_score_adj", 0) or 0),
        footprint=footprint if callable(footprint) else None,
        shed=shed,
        rationale=str(getattr(instance, "oom_rationale", "") or "")
        or f"{name} exposes shed_memory()",
        recoverable=bool(getattr(instance, "oom_recoverable", True)),
    )
    return True


def register_organ(
    name: str,
    *,
    oom_score_adj: int = 0,
    footprint: Callable[[], int | None] | None = None,
    shed: Callable[[], int | None] | None = None,
    rationale: str = "",
    recoverable: bool = True,
    nominal_bytes: int = 0,
) -> OrganPolicy:
    return _POLICY.register(
        name,
        oom_score_adj=oom_score_adj,
        footprint=footprint,
        shed=shed,
        rationale=rationale,
        recoverable=recoverable,
        nominal_bytes=nominal_bytes,
    )


def oom_report() -> dict[str, Any]:
    return _POLICY.report()


def reset_oom_policy_for_test() -> None:
    _POLICY.reset_for_test()


__all__ = [
    "BADNESS_SCALE",
    "OOM_SCORE_ADJ_MAX",
    "OOM_SCORE_ADJ_MIN",
    "OomPolicy",
    "OrganPolicy",
    "ShedEvent",
    "get_oom_policy",
    "oom_report",
    "offer_organ",
    "register_organ",
    "reset_oom_policy_for_test",
]
