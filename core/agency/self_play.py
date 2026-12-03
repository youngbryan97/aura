"""A user's idle window can request a check from the verified practice owner."""

from __future__ import annotations

import math
import time

from core.runtime.service_registry import get_runtime_service


class ContinuousSelfPlay:
    """Forward idle openings to the same flywheel that owns scheduled practice."""

    def __init__(self, idle_threshold_seconds: int = 1800) -> None:
        self.idle_threshold = idle_threshold_seconds

    async def trigger_cycle(self, last_user_interaction: float) -> None:
        if (not math.isfinite(last_user_interaction) or last_user_interaction <= 0
                or time.time() - last_user_interaction < self.idle_threshold):
            return
        practice = get_runtime_service("selfplay_flywheel", default=None)
        request = getattr(practice, "request_practice_check", None)
        if callable(request):
            request()
