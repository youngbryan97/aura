"""What her appraisal of an event moves, put where her feelings are kept.

Her interior appraisal (core/interiority/) works out what an event means to
her and hands it to the affect engine, which caps it by its evidence. What she
feels is `AuraState.affect`, kept by the affect phase, and that phase never
read the engine. An insult was worked out as -0.06 and a kind word as +0.10,
both were reported as landed, and her valence came out the same for each
(measured on 22 December 2026).

The service leaves here what the engine accepted, and the phase takes it, once.
Each part enters by the phase's own rules: valence through the feelings valence
is read from, by their weights in that reading, and a named feeling by its own
strength. Both are a share of the room the feeling has left, at the gain every
percept has.

How rousing or engaging the event was does not enter yet. The engine's figure
for them has no sign, and the phase reads arousal from which feelings moved.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable, Mapping
from typing import Any

logger = logging.getLogger("Aura.Affect.WhatSheMadeOfIt")

__all__ = ["felt_into", "landed", "reset_for_test"]

#: What was accepted of each appraisal and not yet felt: its valence, and each feeling it named with its strength. As many
#: as the service will hold back unapplied (core/interiority/service.py, _MAX_DEFERRED_APPLICATIONS); the oldest go first.
_LANDED: deque[tuple[float, tuple[tuple[str, float], ...]]] = deque(maxlen=64)


def landed(receipt: Mapping[str, Any]) -> None:
    """Keep what the affect engine accepted, as it accepted it: its cap on unevidenced readings stands."""
    accepted = receipt.get("appraisal") or {}
    named = tuple((str(item["emotion"]), float(item["strength"])) for item in receipt.get("emotion_impulses") or ())
    _LANDED.append((float(accepted.get("v", 0.0)), named))


def felt_into(
    affect: Any,
    *,
    fold: Callable[[Any, float, float], None],
    bump: Callable[[dict, str, float], None],
    gain: float,
) -> int:
    """Move her feelings by each appraisal that landed since the last time. Returns how many. Never raises.

    `fold` puts a signed valence into the feelings it is read from and `bump`
    moves one feeling; both are the affect phase's, passed in.
    """
    try:
        emotions = getattr(affect, "emotions", None)
        if not isinstance(emotions, dict):
            return 0
        count = 0
        while _LANDED:
            valence, named = _LANDED.popleft()
            fold(affect, valence, gain)
            for name, strength in named:
                if name in emotions:
                    bump(emotions, name, strength * gain)
            count += 1
        return count
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("what she made of the event did not reach her feelings: %s", exc)
        return 0


def reset_for_test() -> None:
    """Drop what an earlier test left waiting."""
    _LANDED.clear()
