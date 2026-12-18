"""Idempotency keys for side-effecting work.

Why this exists
---------------
Aura produces a receipt for every consequential action, so you can always
see what happened. What a receipt cannot tell you is whether an action
happened *once*. A request that times out on the wire, a paired phone that
resends after a dropped socket, a client that retries a 502 — each arrives
as a fresh, fully authorized call, and the gate approves it again because
it is, on its own terms, a legitimate request. The mail gets sent twice.

OpenClaw's gateway requires an idempotency key on side-effecting methods
and keeps a short-lived dedupe cache so a retry is safe. Same idea here,
adapted to Aura's execution waist rather than a wire protocol.

The replay interval starts when authority and execution have settled. Active
calls and unresolved interruptions retain their keys. At capacity the ledger
defers a new call so an earlier one can still be reconciled and replayed.
The ledger is scoped to the process lifetime.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from core.runtime.lockdep import checked_async_lock
from core.runtime.tool_result_contracts import tool_requires_reconciliation

# Long enough to cover a client retry cycle behind a slow action, short
# enough that a key is never mistaken for durable state. Aura's own
# conversation-lane timeout is ~335s, so a retry provoked by that timeout
# still lands inside the window.
DEFAULT_TTL_SECONDS = 900.0

MAX_ENTRIES = 2048


class IdempotencyAdmissionError(RuntimeError):
    """The replay ledger refused admission before dispatch."""

    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status


@dataclass
class _Entry:
    binding: str
    future: asyncio.Future = field(repr=False)
    replays: int = 0
    expires_at: float | None = None


@dataclass(frozen=True)
class IdempotentOutcome:
    """A result, plus whether this caller is the one that produced it."""

    value: Any
    replayed: bool
    key: str
    replays: int = 0

    def value_saying_so(self, idempotency_key: str) -> Any:
        """The value, marked as a replay when it is one, so no caller counts it twice.

        A caller that cannot tell a replay from an execution will double-count
        it somewhere else. Only a mapping is marked; anything else goes back as
        it came.
        """
        if self.replayed and isinstance(self.value, dict):
            from core.runtime.tool_result_contracts import copy_tool_result

            marked = copy_tool_result(self.value)
            marked.update(idempotent_replay=True, idempotency_key=idempotency_key)
            return marked
        return self.value


class IdempotencyLedger:
    """Keyed single-flight with a short-lived result cache."""

    def __init__(self, *, ttl_seconds: float = DEFAULT_TTL_SECONDS, max_entries: int = MAX_ENTRIES):
        self._ttl = float(ttl_seconds)
        self._max_entries = int(max_entries)
        self._entries: dict[str, _Entry] = {}
        self._lock = checked_async_lock("runtime.idempotency")

    def _evict_expired(self, now: float) -> None:
        expired = [key for key, entry in self._entries.items()
                   if entry.expires_at is not None and entry.expires_at < now]
        for key in expired:
            del self._entries[key]

    async def run_once(
        self,
        key: str,
        factory: Callable[[], Awaitable[Any]],
        *,
        ttl_seconds: float | None = None,
        binding: str = "",
        effect_uncertain: Callable[[], bool] | None = None,
    ) -> IdempotentOutcome:
        """Run or join an exact request and hold the key if its effect is uncertain."""
        normalized = str(key or "").strip()
        if not normalized:
            return IdempotentOutcome(value=await factory(), replayed=False, key="")

        ttl = float(ttl_seconds if ttl_seconds is not None else self._ttl)
        async with self._lock:
            self._evict_expired(time.monotonic())
            entry = self._entries.get(normalized)
            owner = entry is None
            if entry is None:
                if len(self._entries) >= self._max_entries:
                    raise IdempotencyAdmissionError("deferred", "The replay ledger is full.")
                entry = _Entry(binding, asyncio.get_running_loop().create_future())
                self._entries[normalized] = entry
            else:
                if entry.binding != binding:
                    raise IdempotencyAdmissionError(
                        "idempotency_conflict", "That request key already names different arguments.",
                    )
                entry.replays += 1
            replays = entry.replays

        if not owner:
            value = await asyncio.shield(entry.future)
            return IdempotentOutcome(value=value, replayed=True, key=normalized, replays=replays)

        # Settle with no await between the effect return and the shared outcome.
        # In-flight entries are never evicted, so this is still the same entry.
        try:
            value = await factory()
        except BaseException as exc:
            if effect_uncertain is not None and effect_uncertain():
                entry.future.set_result({
                    "ok": False,
                    "error": "This request was interrupted after dispatch. Check its effect before repeating it.",
                    "manual_reconciliation_required": True,
                    "retryable": False,
                })
            else:
                del self._entries[normalized]
                entry.future.set_exception(exc)
                entry.future.exception()
            raise

        if not tool_requires_reconciliation(value):
            entry.expires_at = time.monotonic() + ttl
        entry.future.set_result(value)
        return IdempotentOutcome(value=value, replayed=False, key=normalized, replays=0)

    async def seen(self, key: str) -> bool:
        normalized = str(key or "").strip()
        if not normalized:
            return False
        async with self._lock:
            self._evict_expired(time.monotonic())
            return normalized in self._entries

    async def clear(self) -> None:
        async with self._lock:
            self._entries = {key: entry for key, entry in self._entries.items() if not entry.future.done()}


_ledger: IdempotencyLedger | None = None


def get_idempotency_ledger() -> IdempotencyLedger:
    global _ledger
    if _ledger is None:
        _ledger = IdempotencyLedger()
    return _ledger


def reset_idempotency_ledger_for_test() -> None:
    global _ledger
    _ledger = None


# Effect scopes that change nothing. A repeat costs nothing, so a key is
# neither required nor useful.
READ_ONLY_EFFECT_SCOPES = frozenset({"read_only", "status"})


def requires_idempotency_key(*, effect_scope: str, source: str) -> bool:
    """Whether this call must carry a key to be allowed to proceed.

    Deliberately narrow. Requiring a key everywhere would break every
    internal caller for no benefit — internal calls are not retried across
    a network, which is the only place duplicate delivery comes from. The
    rule is: work that changes something, arriving from somewhere that can
    resend it.
    """
    scope = str(effect_scope or "").strip().lower()
    if scope in READ_ONLY_EFFECT_SCOPES:
        return False
    origin = str(source or "").strip().lower()
    return origin.startswith(("paired_device", "remote", "webhook", "channel"))
