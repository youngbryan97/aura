"""A value collected off the event loop and read from a snapshot on it.

The integrity block of the health report learned this the hard way (see
``core/runtime/health_contract.py``, 2026-07-29: a 103.8s stall from a
health report collecting inline on the loop). The health FRAGMENTS kept
collecting inline — a connector registry read from disk inside a health
pulse was a 5.8s loop stall on 2026-09-16 — so the discipline is one class
that any collector can wear:

One reader reserves a refresh. On the event loop it starts a collector
thread. Other readers keep the latest measurement with its age, even when
a refresh fails. Collection runs without holding the snapshot lock.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any, Generic, TypeVar

from core.runtime.lockdep import LockRank, checked_lock

logger = logging.getLogger("Aura.OffLoopSnapshot")

T = TypeVar("T")


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    # not a failure: no running loop is the answer to the question asked.
    except RuntimeError:
        return False
    return True


class OffLoopSnapshot(Generic[T]):
    """One collector, one snapshot, one refresher thread at a time."""

    def __init__(
        self,
        name: str,
        collect: Callable[[], T],
        *,
        ttl_s: float,
        empty: Callable[[], T],
    ) -> None:
        self.name = str(name)
        self._collect = collect
        self._ttl_s = max(0.0, float(ttl_s))
        self._empty = empty
        self._lock = checked_lock(f"off_loop_snapshot.{self.name}", rank=LockRank.LEAF)
        self._value: T | None = None
        self._at = 0.0
        self._last_attempt: float | None = None
        self._failure: str | None = None
        self._collecting: Future[None] | None = None
        self.collections = 0
        self.loop_serves = 0

    def reset_for_test(self) -> None:
        with self._lock:
            self._value = None
            self._at = 0.0
            self._last_attempt = None
            self._failure = None
            self._collecting = None
            self.collections = 0
            self.loop_serves = 0

    def _finish(self, ticket: Future[None], value: T | None, failure: str | None) -> None:
        finished = time.monotonic()
        with self._lock:
            if self._collecting is ticket:
                if failure is None:
                    self._value = value
                    self._at = finished
                self._last_attempt = finished
                self._failure = failure
                self.collections += 1
                self._collecting = None
        ticket.set_result(None)

    def _run(self, ticket: Future[None]) -> None:
        value = None
        failure = "collector_interrupted"
        try:
            value = self._collect()
        except Exception as exc:  # noqa: BLE001 — collectors are supplied by independent services
            failure = type(exc).__name__
            logger.warning("%s: collection failed: %s", self.name, exc)
        else:
            failure = None
        finally:
            self._finish(ticket, value, failure)

    def read(self) -> tuple[T, dict[str, Any]]:
        """Read the latest measurement and its age, arranging a single refresh when due."""
        on_loop = _on_event_loop()
        now = time.monotonic()
        ticket = None
        with self._lock:
            value, captured, failure = self._value, self._at, self._failure
            fresh = value is not None and now - captured < self._ttl_s
            due = self._last_attempt is None or now - self._last_attempt >= self._ttl_s
            if not fresh and self._collecting is None and due:
                ticket = Future()
                ticket.set_running_or_notify_cancel()
                self._collecting = ticket
            refreshing = self._collecting is not None
            if on_loop and not fresh:
                self.loop_serves += 1

        if ticket is not None and on_loop:
            try:
                threading.Thread(target=self._run, args=(ticket,), name=f"snapshot-{self.name}", daemon=True).start()
            except RuntimeError as exc:
                self._finish(ticket, None, type(exc).__name__)
                failure, refreshing = type(exc).__name__, False
        elif ticket is not None:
            self._run(ticket)
            with self._lock:
                value, captured, failure = self._value, self._at, self._failure
                refreshing = self._collecting is not None
            now = time.monotonic()
            fresh = value is not None and failure is None

        age = round(max(0.0, now - captured), 3) if value is not None else None
        how: dict[str, Any] = {"collected": value is not None, "age_s": age}
        if value is not None:
            how["stale"] = not fresh
        elif failure is None:
            how["warming"] = True
        if failure is not None:
            how["collection_error"] = failure
        if refreshing:
            how["refreshing"] = True
        return value if value is not None else self._empty(), how

    async def wait_for_initial(self, *, timeout_s: float) -> None:
        """Start or join a cold collection within the caller's wait budget."""
        with self._lock:
            if self._value is not None:
                return
        self.read()
        with self._lock:
            pending = self._collecting if self._value is None else None
        if pending is not None:
            try:
                await asyncio.wait_for(asyncio.wrap_future(pending), timeout=timeout_s)
            except TimeoutError:
                # The worker still owns its running ticket.
                return


__all__ = ["OffLoopSnapshot"]
