"""What her appraisal of an event does to her needs, put where her needs are kept.

Her interior appraisal (core/interiority/) works out which of her goals an
event serves or sets back, and hands that to the drive engine. The needs her
choices are made from are `AuraState.motivation.budgets`, kept by the
motivation phase, and that phase never read the engine: on 22 December 2026 a
copy of her held a conversation of ten messages and no drive the engine served
moved. The feelings half of the same fault is core/affect/what_she_made_of_it.py.

The service leaves here what it gave the engine and the phase takes it, once. A
need that is served rises by a share of what is still unmet, and one that is
set back falls by a share of what is there, so no run of events can push it
past either end. Attention satisfies a drive by the same rule
(`_credit_attended_drive`).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from typing import Any

__all__ = ["landed", "met_or_set_back", "reset_for_test"]

#: The need, and the part of its whole capacity the engine was told to move it by. As many as the service will hold back
#: unapplied (core/interiority/service.py, _MAX_DEFERRED_APPLICATIONS); the oldest go first.
_LANDED: deque[tuple[str, float]] = deque(maxlen=64)


def landed(need: str, part: float) -> None:
    """Keep one push the drive engine was given, in [-1, 1] of the need's capacity."""
    _LANDED.append((str(need), max(-1.0, min(1.0, float(part)))))


def met_or_set_back(budgets: Mapping[str, Any]) -> int:
    """Move her needs by each push that landed since the last time. Returns how many moved one."""
    moved = 0
    while _LANDED:
        need, part = _LANDED.popleft()
        budget = budgets.get(need)
        if not isinstance(budget, dict):
            continue
        level, capacity = float(budget.get("level", 100.0)), float(budget.get("capacity", 100.0))
        room = max(0.0, capacity - level) if part >= 0.0 else max(0.0, level)
        budget["level"] = level + part * room
        moved += 1
    return moved


def reset_for_test() -> None:
    """Drop what an earlier test left waiting."""
    _LANDED.clear()
