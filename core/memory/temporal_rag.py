"""Date and order retrieved evidence for conversation."""

from __future__ import annotations

import asyncio
import math
import time
from datetime import UTC, datetime
from typing import Any


class TimeWeightedRetriever:
    def _apply_seasonal_context(self, text: str, timestamp: float, *, now: float | None = None) -> str:
        """Keep recent times distinct and preserve the dates of older records."""
        now = time.time() if now is None else now
        seconds_old = now - timestamp
        if timestamp <= 0 or seconds_old < 0 or not math.isfinite(seconds_old):
            return f"[Time unknown] {text}"
        days_old = int(seconds_old / 86400)
        if seconds_old < 3600:
            minutes = max(1, int(seconds_old / 60))
            return f"[{minutes} minute{'s' if minutes != 1 else ''} ago] {text}"
        if days_old == 0:
            hours = int(seconds_old / 3600)
            return f"[{hours} hour{'s' if hours != 1 else ''} ago] {text}"
        if days_old < 30:
            return f"[{days_old} day{'s' if days_old != 1 else ''} ago] {text}"
        return f"[{datetime.fromtimestamp(timestamp, UTC).date().isoformat()}] {text}"

    async def rerank_and_format(self, raw_results: list[dict[Any, Any]], limit: int = 4) -> str:
        """Keep relevance primary and use known evidence times to break ties."""
        if not raw_results:
            return ""

        def _process() -> str:
            reference = time.time()
            scored: list[tuple[float, float | None, str]] = []
            for res in raw_results:
                metadata = res.get("metadata") or {}
                if not isinstance(metadata, dict):
                    metadata = {}
                relevance = res.get("similarity_score", res.get("score"))
                timestamp = res.get("timestamp", metadata.get("timestamp"))
                known_time = type(timestamp) in (float, int) and 0 < timestamp <= reference
                text = str(res.get("text") or res.get("content") or "").strip()
                if text:
                    finite_score = type(relevance) in (float, int) and -math.inf < relevance < math.inf
                    scored.append((relevance if finite_score else -math.inf, timestamp if known_time else None, text))

            scored.sort(key=lambda row: (row[0], row[1] or 0.0), reverse=True)
            return "\n".join(
                f"• {self._apply_seasonal_context(text, timestamp, now=reference)}" if timestamp is not None
                else f"• [Time unknown] {text}"
                for _, timestamp, text in scored[:limit]
            )

        formatted_text = await asyncio.to_thread(_process)
        return f"\n[SUBCONSCIOUS TEMPORAL RECALL]\n{formatted_text}\n" if formatted_text else ""
