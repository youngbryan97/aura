"""core/capabilities/clipboard_manager.py — Clipboard Operations with History
==============================================================================
Manages clipboard state for paste operations with undo/restore.
"""
from __future__ import annotations

import logging
import subprocess
from collections import deque
from typing import Any, Deque, Dict, Optional

from core.runtime.component_health import ComponentHealth
from core.runtime.errors import record_degradation
from core.runtime.lockdep import checked_async_lock
from core.runtime.service_registry import register_runtime_service
from core.runtime.subprocess_gateway import get_subprocess_gateway

logger = logging.getLogger("Aura.ClipboardManager")


class ClipboardManager:
    """Clipboard operations with history and undo."""

    def __init__(self, max_history: int = 20) -> None:
        self._history: Deque[tuple[str, str]] = deque(maxlen=max_history)
        self._started = False
        self._mutation_lane = checked_async_lock("capabilities.clipboard_manager.mutation")
        self._health = ComponentHealth(None, "no clipboard operation has been observed")

    async def start(self) -> None:
        if self._started:
            return
        register_runtime_service("clipboard_manager", self, required=False)
        self._started = True
        logger.info("ClipboardManager ONLINE")

    async def get(self) -> str | None:
        """Read text, preserving the difference between empty and unavailable."""
        try:
            result = await get_subprocess_gateway().run_async(
                ["pbpaste"], read_only=True, check=True, timeout=2.0,
                source="clipboard_manager.get", accelerator_capability="none",
            )
        except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
            self._observe_failure("read", exc)
            return None
        self._health = ComponentHealth(1.0, "clipboard text read completed").at_sample()
        return result.stdout

    async def _write(self, text: str) -> bool:
        try:
            await get_subprocess_gateway().run_async(
                ["pbcopy"], input=text, check=True, timeout=2.0,
                source="clipboard_manager.set", accelerator_capability="none",
            )
        except (OSError, subprocess.SubprocessError, RuntimeError, UnicodeError) as exc:
            self._observe_failure("write", exc)
            return False
        self._health = ComponentHealth(1.0, "clipboard text write completed").at_sample()
        return True

    async def set(self, text: str) -> bool:
        """Set clipboard content and remember the previous observed value."""
        async with self._mutation_lane:
            return await self._set(text)

    async def _set(self, text: str) -> bool:
        previous = await self.get()
        if not await self._write(text):
            return False
        if previous is not None and previous != text:
            self._history.append((previous, text))
        return True

    async def paste(self) -> bool:
        """Deliver the host's paste keystroke."""
        async with self._mutation_lane:
            return await self._paste()

    async def _paste(self) -> bool:
        try:
            from core.capabilities.host_automation import AppleScriptRunner

            receipt = await AppleScriptRunner.run(
                'tell application "System Events" to keystroke "v" using command down',
                timeout=3.0,
            )
        except (ImportError, RuntimeError) as exc:
            self._observe_failure("paste", exc)
            return False
        self._health = (
            ComponentHealth(1.0, "clipboard paste shortcut was accepted")
            if receipt.success else ComponentHealth(0.0, "clipboard paste shortcut failed")
        ).at_sample()
        return receipt.success

    async def set_and_paste(self, text: str) -> bool:
        async with self._mutation_lane:
            return await self._set(text) and await self._paste()

    async def restore_previous(self) -> bool:
        """Undo our latest write while its observed value is still present."""
        async with self._mutation_lane:
            if not self._history:
                return False
            previous, written = self._history[-1]
            current = await self.get()
            if current != written or not await self._write(previous):
                return False
            self._history.pop()
            return True

    def _observe_failure(self, operation: str, error: BaseException) -> None:
        self._health = ComponentHealth(0.0, f"clipboard {operation} failed: {type(error).__name__}").at_sample()
        # The gateway's exception can carry captured clipboard contents.
        record_degradation(f"clipboard.{operation}", RuntimeError(type(error).__name__))

    def observe_health(self) -> ComponentHealth:
        return self._health

    def get_status(self) -> Dict[str, Any]:
        return {
            "history_size": len(self._history),
        }


_instance: Optional[ClipboardManager] = None


def get_clipboard_manager() -> ClipboardManager:
    global _instance
    if _instance is None:
        _instance = ClipboardManager()
    return _instance


__all__ = ["ClipboardManager", "get_clipboard_manager"]
