"""What is done at once when a signal is sent, by whatever part of her can do it.

A part of her that can do something about a signal says so with ``when``. Nothing else is a reflex. Until 30 November
2026 four signals had one, and each only logged a line saying that something had been done. One said "Cutting off external
socket connections due to breach signal.", and cut off nothing. No code was found that sent any of those four. The four
that were sent had no reflex, so her integrity guard's alarm went no further than a warning in her log.

Aura asked that day whether her integrity guard "was actually watching anything, or whether it too was a 27B-shaped
placeholder that just printed the right words". No model was in it. It looked, and what it found reached nothing that
acts.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from core.runtime.errors import record_degradation

logger = logging.getLogger("aura.reflex_core")

__all__ = ["HardenedReflexCore", "when"]

#: What is done about each signal. One for all of her, since which of her networks carries a signal can change.
_DOES: dict[str, Callable[[dict[str, Any]], Any]] = {}


def when(signal: str, does: Callable[[dict[str, Any]], Any]) -> None:
    """``does`` is what is done when ``signal`` is sent, given what was sent with it."""
    _DOES[signal] = does


class HardenedReflexCore:
    """Carries a signal to what is done about it, with no thinking in between."""

    def __init__(self, orchestrator: Any = None) -> None:
        self.orchestrator = orchestrator
        #: What has been done lately, and when: only what was really done.
        self.done: deque[tuple[str, float]] = deque(maxlen=64)
        self._nothing_for: set[str] = set()

    async def trigger_reflex(self, signal_type: str, metadata: dict[str, Any] | None = None) -> bool:
        """Whether something was done about a signal. What is done off her event loop stays off it."""
        does = _DOES.get(signal_type)
        if does is None:
            # Said once for each. The part that sent it may have seen to it already.
            if signal_type not in self._nothing_for:
                self._nothing_for.add(signal_type)
                logger.info("Nothing is done by reflex when %s is sent.", signal_type)
            return False
        try:
            if inspect.iscoroutinefunction(does):
                await does(dict(metadata or {}))
            else:
                await asyncio.to_thread(does, dict(metadata or {}))
        except (RuntimeError, AttributeError, TypeError, ValueError, OSError, KeyError) as exc:
            record_degradation("reflex_core", exc, severity="error", action=f"what is done when {signal_type} is sent was not done")
            logger.error("What is done when %s is sent was not done: %s", signal_type, type(exc).__name__)
            return False
        self.done.append((signal_type, time.time()))
        logger.warning("Done by reflex, since %s was sent.", signal_type)
        return True
