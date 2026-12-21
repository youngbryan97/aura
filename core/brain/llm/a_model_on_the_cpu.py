"""A model loaded for the device its worker runs on: on the CPU, in numbers the CPU gets right, read in steps a cancel can end.

Her smallest model is her emergency lane and runs on the CPU, so that it is there when the GPU is not. Its packed weights keep
their scales in bfloat16. Measured 21 December 2026 with mlx 0.32.0, each packed layer worked out in bfloat16 on the CPU is 5 to
8.5 parts in 100 away from what the same weights give unpacked, and takes some 25 times as long as in float32, which is exact.
One token through the model took 13.5 seconds.

It also read a prompt in steps of 512 tokens, a size chosen for the GPU, and a cancel is looked for between two steps. From 16
to 21 December 2026 her log has 363 cancels on that lane that its worker never answered, each waited on for a median of 48
seconds and then ended by killing the worker. So on the CPU the step is as many tokens as this model reads in STEP_LASTS_S,
timed once when it is loaded.
"""
from __future__ import annotations

import logging
import time
from typing import Any

logger = logging.getLogger("Aura.ModelOnTheCpu")

__all__ = ["STEP_LASTS_S", "load_for_this_device", "reading_step"]

#: How long one step of reading may keep a cancel waiting: a sixth of the 12 seconds her client waits for an answer to one.
STEP_LASTS_S = 2.0
#: How many tokens are read to time it, after as many again that are not timed.
_TIMED = 4

#: How many tokens this worker's model reads in STEP_LASTS_S on the CPU; None on the GPU. One worker holds one model.
_step: int | None = None


def load_for_this_device(model_path: str, **how: Any) -> tuple[Any, Any]:
    """``mlx_lm.load``, and what a model needs besides where this process computes on the CPU."""
    import mlx.core as mx
    import mlx_lm

    global _step
    model, tokenizer = mlx_lm.load(model_path, **how)
    _step = None
    if mx.default_device() == mx.cpu:
        model.set_dtype(mx.float32)
        mx.eval(model.parameters())
        _step = _tokens_read_in(model, STEP_LASTS_S)
        logger.info("On the CPU: worked out in float32, and read %d token(s) at a time.", _step)
    return model, tokenizer


def _tokens_read_in(model: Any, seconds: float) -> int:
    import mlx.core as mx

    took = seconds
    for _ in range(2):
        began = time.perf_counter()
        mx.eval(model(mx.zeros((1, _TIMED), dtype=mx.int32)))
        took = time.perf_counter() - began
    return max(1, int(_TIMED * seconds / max(took, 1e-6)))


def reading_step(chosen: int) -> int:
    """The step to read a prompt in: the one chosen for the model's size, and no longer than a cancel may wait."""
    return chosen if _step is None else min(chosen, _step)
