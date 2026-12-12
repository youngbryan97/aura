"""Grassmann state integers, from the worker process to the one that measures Φ.

The blocker, stated exactly. The residual sampler inside the steering hook
resolves PhiCore with ``ServiceContainer.has("phi_core")`` — an IN-PROCESS
lookup. Generation does not run in that process:

    core/brain/llm/mlx_client.py:7515
    p = ctx.Process(target=_mlx_worker_loop, args=(..., self._substrate_mem, ...))

The hook lives in the MLX worker subprocess; PhiCore is registered in the main
runtime. They have never shared a process, so the lookup returned False on every
token and the activation-grounded complex stayed empty forever. Measured on a
boot with three hooks installed and seven real generations:

    residual_stream_grassmann (insufficient_history:0/50 grassmann transitions)

Zero. That is the whole reason no activation-grounded live Φ has ever existed.

WHY A RING AND NOT THE RESPONSE PAYLOAD. Threading samples through the
generation result would edit the hot path and serialise per token, on the one
path where latency decides whether a turn survives. The precedent for crossing
this boundary is already here — ``_substrate_mem`` is a shared array passed
parent→worker carrying substrate state for steering. This mirrors it in
reverse, and it is cheap because the Grassmann encoder has already done the
expensive part: a ~5120-dimensional residual vector is reduced, in the worker,
to an 8-bit state. Each shared word carries that state and its sequence number.

The worker writes without a lock. The parent can read the latest continuous
suffix after a wrap. A sequence check rejects slots overwritten during copying.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("Aura.PhiResidualChannel")

#: Slots in the ring. At the default sample-every-32-tokens this holds far more
#: than MIN_HISTORY_FOR_TPM, so a parent that drains on any reasonable cadence
#: loses nothing.
RING_SLOTS = 4096

#: Write count, producer epoch, source layer, encoder width, and states.
_COUNTER_INDEX = 0
_STREAM_VERSION_INDEX = 1
_LAYER_INDEX = 2
_WIDTH_INDEX = 3
_FIRST_SLOT = 4
CHANNEL_LENGTH = RING_SLOTS + _FIRST_SLOT


def create_channel(mp_context: Any) -> Any:
    """Allocate the shared ring. Called in the parent, before the fork."""
    try:
        return mp_context.Array("q", CHANNEL_LENGTH, lock=False)
    except (AttributeError, OSError, ValueError) as exc:
        logger.warning("Phi residual channel unavailable: %s", exc)
        return None



def begin_stream(channel: Any, layer: int, *, encoder_width: int | None = None) -> None:
    """Start a distinct encoder lifetime before publishing its first sample."""
    previous = int(channel[_STREAM_VERSION_INDEX])
    updating = previous + (2 if previous % 2 else 1)
    channel[_STREAM_VERSION_INDEX] = updating
    channel[_COUNTER_INDEX] = 0
    channel[_LAYER_INDEX] = layer
    channel[_WIDTH_INDEX] = encoder_width or 0
    channel[_STREAM_VERSION_INDEX] = updating + 1


def stream_identity(channel: Any) -> tuple[int, int | None, int | None] | None:
    """Return the encoder identity and width under the same epoch check."""
    version = int(channel[_STREAM_VERSION_INDEX])
    if version % 2:
        return None
    layer = int(channel[_LAYER_INDEX]) if version else None
    width = (int(channel[_WIDTH_INDEX]) or None) if version else None
    return (version // 2, layer, width) if int(channel[_STREAM_VERSION_INDEX]) == version else None


def publish_state(channel: Any, state: int) -> bool:
    """Worker side: record one Grassmann state. Never raises, never blocks.

    A failure here must cost a telemetry sample and nothing else — this runs
    inside the forward pass of a transformer block.
    """
    if channel is None:
        return False
    try:
        count = int(channel[_COUNTER_INDEX])
        channel[_FIRST_SLOT + (count % RING_SLOTS)] = ((count + 1) << 8) | (int(state) & 0xFF)
        # The counter is bumped AFTER the slot is written, so a reader that
        # races sees a smaller count rather than an unwritten slot.
        channel[_COUNTER_INDEX] = count + 1
        return True
    # not a failure: a channel that will not take the write published nothing, and
    # False says so to the caller.
    except (IndexError, OSError, TypeError, ValueError):
        return False



def published_count(channel: Any) -> int:
    if channel is None:
        return 0
    try:
        stream = stream_identity(channel)
        count = int(channel[_COUNTER_INDEX])
        return max(0, count) if stream is not None and stream == stream_identity(channel) else 0
    except (IndexError, OSError, TypeError, ValueError):
        return 0

def drain(channel: Any, since: int) -> tuple[list[int], int]:
    """Parent side: states written after ``since``, and the new counter.

    Returns ``([], since)`` when nothing is new. When more than ``RING_SLOTS``
    have been written since the last drain, return the contiguous suffix.
    The caller can detect a skipped interval from the cursor and batch length.
    """
    if channel is None:
        return ([], int(since))
    try:
        stream = stream_identity(channel)
        if stream is None:
            return ([], int(since))
        count = int(channel[_COUNTER_INDEX])
    except (IndexError, OSError, TypeError, ValueError):
        return ([], int(since))

    start = max(int(since), 0)
    if count <= start:
        return ([], count) if stream == stream_identity(channel) else ([], int(since))
    if count - start > RING_SLOTS:
        logger.debug(
            "Phi residual ring wrapped: %d states written since the last drain, "
            "keeping the most recent %d.",
            count - start,
            RING_SLOTS,
        )
        start = count - RING_SLOTS

    states: list[int] = []
    try:
        for index in range(start, count):
            word = int(channel[_FIRST_SLOT + (index % RING_SLOTS)])
            if word >> 8 != index + 1:
                return ([], int(since))
            states.append(word & 0xFF)
        if stream != stream_identity(channel):
            return ([], int(since))
    except (IndexError, OSError, TypeError, ValueError):
        return ([], int(since))
    return (states, count)


__all__ = [
    "CHANNEL_LENGTH",
    "RING_SLOTS",
    "create_channel",
    "drain",
    "publish_state",
]
