"""Observed timing of the most recent measured foreground generation."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from threading import Lock


@dataclass(frozen=True, slots=True)
class GenerationTiming:
    request_id: str
    model: str
    observed_at: float
    prefill_tps: float | None
    decode_tps: float | None


_latest: GenerationTiming | None = None
_lock = Lock()


def _rate(performance: Mapping[str, object], count_key: str, rate_key: str) -> float | None:
    count = performance.get(count_key)
    value = performance.get(rate_key)
    if type(count) is not int or count <= 0 or type(value) not in (int, float):
        return None
    try:
        rate = float(value)
    except OverflowError:
        return None
    return rate if math.isfinite(rate) and rate > 0.0 else None


def record_foreground_generation_timing(
    *, model: str, request_id: str, performance: Mapping[str, object],
) -> None:
    """Publish the worker's own stage rates with their generation identity."""
    prefill = _rate(performance, "prompt_tokens", "prompt_tps")
    decode = _rate(performance, "generation_tokens", "generation_tps")
    if not model or not request_id or (prefill is None and decode is None):
        return
    global _latest
    with _lock:
        if _latest is None or _latest.request_id != request_id:
            _latest = GenerationTiming(request_id, model, time.time(), prefill, decode)


def latest_foreground_generation_timing() -> GenerationTiming | None:
    with _lock:
        return _latest
