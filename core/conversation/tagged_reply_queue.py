"""
Request-scoped reply delivery for Aura.

This replaces the old "shared reply queue + global flush" pattern with a queue
that preserves reply ownership across overlapping user, voice, and autonomous
flows. It remains compatible with the plain queue interface most of Aura uses.
"""
from __future__ import annotations

import asyncio
import contextvars
import logging
import time
import uuid
from collections import defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from core.runtime.errors import record_degradation
from core.runtime.lockdep import LockRank, checked_lock

logger = logging.getLogger("Aura.TaggedReplyQueue")

_reply_origin_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "aura_reply_origin",
    default="",
)
_reply_session_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "aura_reply_session_id",
    default="",
)


def current_reply_origin(default: str = "system") -> str:
    """Return the current request-scoped reply origin."""
    return str(_reply_origin_var.get() or default)


def current_reply_session_id(default: str = "") -> str:
    """Return the current request-scoped reply session id."""
    return str(_reply_session_id_var.get() or default)


@contextmanager
def reply_delivery_scope(origin: str, session_id: str = ""):
    """Scope reply emissions to a specific logical request.

    ContextVars propagate across awaits and newly created asyncio tasks, which
    lets late output still find the correct waiting caller.
    """
    resolved_origin = str(origin or "system")
    resolved_session_id = str(session_id or uuid.uuid4())
    origin_token = _reply_origin_var.set(resolved_origin)
    session_token = _reply_session_id_var.set(resolved_session_id)
    try:
        yield resolved_session_id
    finally:
        _reply_origin_var.reset(origin_token)
        _reply_session_id_var.reset(session_token)


@dataclass
class TaggedReply:
    content: Any
    origin: str
    session_id: str = ""
    timestamp: float = field(default_factory=lambda: time.time())
    request_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])

    def is_for(self, origin: str, session_id: str = "") -> bool:
        if self.origin != origin:
            return False
        if session_id:
            return self.session_id == session_id
        return True


class TaggedReplyQueue:
    """One bounded buffer across threads, with cancellable readiness notifications."""

    STALE_AFTER_SECONDS = 30.0

    def __init__(self, maxsize: int = 50):
        self.maxsize = maxsize
        self._replies: deque[TaggedReply] = deque()
        self._lock = checked_lock(f"tagged_reply_queue.{id(self):x}", rank=LockRank.RESOURCE)
        self._waiters: dict[tuple[str | None, str], set[asyncio.Future[None]]] = defaultdict(set)
        self._unfinished = 0

    def _prune(self) -> None:
        after = time.time() - self.STALE_AFTER_SECONDS
        kept = deque(reply for reply in self._replies if reply.timestamp >= after)
        self._unfinished -= len(self._replies) - len(kept)
        self._replies = kept

    def _owner_key(self, reply: TaggedReply) -> tuple[str | None, str]:
        for key in ((reply.origin, reply.session_id), (reply.origin, "")):
            if any(not waiter.cancelled() and not waiter.get_loop().is_closed()
                   for waiter in self._waiters.get(key, ())):
                return key
        return (None, "")

    def _take(self, origin: str | None, session: str) -> TaggedReply | None:
        self._prune()
        key = origin, session
        for index, reply in enumerate(self._replies):
            if origin is not None and not reply.is_for(origin, session):
                continue
            claimed_by = self._owner_key(reply)
            if claimed_by != (None, "") and claimed_by != key:
                continue
            del self._replies[index]
            return reply
        return None

    @staticmethod
    def _notify(waiters: tuple[asyncio.Future[None], ...]) -> None:
        def ready(waiter: asyncio.Future[None]) -> None:
            if not waiter.done():
                waiter.set_result(None)

        for waiter in waiters:
            loop = waiter.get_loop()
            try:
                loop.call_soon_threadsafe(ready, waiter)
            except RuntimeError:
                if not loop.is_closed():
                    raise

    async def put(
        self, content: Any, origin: str | None = None, session_id: str | None = None,
    ) -> None:
        self.put_nowait(content, origin=origin, session_id=session_id)

    def put_nowait(
        self, content: Any, origin: str | None = None, session_id: str | None = None,
    ) -> None:
        reply = content if isinstance(content, TaggedReply) else TaggedReply(
            content, str(origin or current_reply_origin()),
            str(session_id if session_id is not None else current_reply_session_id()),
        )
        with self._lock:
            self._prune()
            dropped = None
            if self.maxsize > 0 and len(self._replies) >= self.maxsize:
                for index, existing in enumerate(self._replies):
                    if self._owner_key(existing) == (None, ""):
                        dropped = existing
                        del self._replies[index]
                        self._unfinished -= 1
                        break
                else:
                    raise asyncio.QueueFull
            self._replies.append(reply)
            self._unfinished += 1
            waiters = tuple(self._waiters.get(self._owner_key(reply), ()))
        if dropped is not None:
            logger.warning("Reply queue full; dropped oldest unclaimed reply (origin=%s)", dropped.origin)
        self._notify(waiters)

    async def _wait(self, origin: str | None, session: str) -> Any:
        loop = asyncio.get_running_loop()
        key = origin, session
        waiter = loop.create_future()
        with self._lock:
            self._waiters[key].add(waiter)
        try:
            while True:
                with self._lock:
                    reply = self._take(origin, session)
                    if reply is not None:
                        return reply.content
                    if waiter.done():
                        self._waiters[key].remove(waiter)
                        waiter = loop.create_future()
                        self._waiters[key].add(waiter)
                # Only the consumer can remove a reply. Cancelling a
                # notification leaves the buffered reply available.
                await waiter
        finally:
            with self._lock:
                waiters = self._waiters[key]
                waiters.remove(waiter)
                if not waiters:
                    del self._waiters[key]
                wake = {pending for reply in self._replies
                        for pending in self._waiters.get(self._owner_key(reply), ())}
            self._notify(tuple(wake))

    async def get(self) -> Any:
        return await self._wait(None, "")

    def get_nowait(self) -> Any:
        with self._lock:
            reply = self._take(None, "")
            if reply is None:
                raise asyncio.QueueEmpty
            return reply.content

    async def get_for_origin(  # noqa: ASYNC109 - public compatibility timeout
        self, origin: str, session_id: str = "", timeout: float = 120.0,  # noqa: ASYNC109
    ) -> Any | None:
        if timeout <= 0:
            return None
        try:
            async with asyncio.timeout(timeout):
                return await self._wait(str(origin), str(session_id or ""))
        except TimeoutError:
            logger.warning("Timed out waiting for reply origin=%s after %.0fs", origin, timeout)
            return None

    async def flush_origin(self, origin: str) -> None:
        with self._lock:
            kept = deque(reply for reply in self._replies if reply.origin != origin)
            self._unfinished -= len(self._replies) - len(kept)
            self._replies = kept

    async def flush_all(self) -> None:
        with self._lock:
            self._unfinished -= len(self._replies)
            self._replies.clear()

    def task_done(self) -> None:
        with self._lock:
            if self._unfinished > 0:
                self._unfinished -= 1
                return
        record_degradation("tagged_reply_queue", ValueError("task_done called too many times"))

    def qsize(self) -> int:
        with self._lock:
            self._prune()
            return len(self._replies)

    def size(self) -> int:
        return self.qsize()

    def empty(self) -> bool:
        return self.qsize() == 0

    def full(self) -> bool:
        return self.maxsize > 0 and self.qsize() >= self.maxsize
