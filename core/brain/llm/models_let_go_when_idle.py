"""Models held outside her language lanes, let go when nothing has used them for a while.

Her language models were let go so (mlx_client.scavenge_idle_model_vram). Her eyes and her image model were not: once
used, each stayed until she was closed. LIVE 30 November 2026 her image model was about 10 GB of her own process and her
eyes were 3.7 GB, and with them she was at 51.6 GB of the 57.2 GB she may have. Past four fifths of it, all she does in
the background is put off (core/organism/welfare.py), and nothing there gives any back. She did nothing on her own time
for five hours, with 47 GB of the machine's memory free.

Whatever holds a model says so here, and lets it go when it is asked to and has not been used for long enough. That is
sooner where memory is wanted: where the machine is short of it, or where hers is what puts off what she does.

Her language lanes asked only after the machine. LIVE 11 December 2026 the lane for her background thinking, 12 GB, put
her at 46 to 47 GB of the 57.2 GB she may have and was used for one short thought every five to ten minutes, so it was
never idle for the fifteen it would have taken: her practice waited on her own ceiling for 738 minutes of that day.

A model let go for that is not loaded again for background work while loading it would put her back past the line.
LIVE 14 December 2026, from 23:17 to 23:42, her background lane was let go five times and loaded again 132, 17, 35,
34 and 48 s later, and her practice waited on her own ceiling the whole time: the lane is let go only once nothing has
used it for over a minute and a half, and her practice asks once a minute.
"""
from __future__ import annotations

import logging
import os
import weakref
from typing import Any

from core.runtime.lockdep import checked_lock

logger = logging.getLogger("Aura.ModelsLetGoWhenIdle")

__all__ = ["held_when_let_go", "hers_puts_off_what_she_does", "holders", "holds_a_model", "memory_is_wanted",
           "not_idle_yet", "what_loading_it_would_hold_back"]

_HOLDERS: weakref.WeakSet[Any] = weakref.WeakSet()
#: What each model's process held, in MB, the last time it was let go: its own measure of what loading it again takes.
_HELD_MB: dict[str, float] = {}
_LOCK = checked_lock("brain.llm.models_let_go_when_idle")


def holds_a_model(holder: Any) -> None:
    """``holder`` can hold a model, and has a ``maybe_unload_idle`` as her language lanes do. It is asked for as long as
    it is there."""
    with _LOCK:
        _HOLDERS.add(holder)


def holders() -> list[Any]:
    """All that can hold one now."""
    with _LOCK:
        return list(_HOLDERS)


def held_when_let_go(model_path: str, held_bytes: int) -> None:
    """What the process of the model at ``model_path`` held as it was let go."""
    if held_bytes > 0:
        with _LOCK:
            _HELD_MB[os.path.basename(str(model_path))] = held_bytes / (1024 * 1024)


def what_loading_it_would_hold_back(model_path: str) -> str:
    """Why the model at ``model_path`` is not to be loaded for background work: the reason all her optional work would
    be held back with it loaded, read for what its checkpoint is projected to take or what it held the last time it was
    let go, whichever is more. "" where it would hold nothing back, or where that cannot be told."""
    try:
        from core.brain.llm.how_big_is_the_checkpoint import _projected_model_footprint_gb
        from core.organism.welfare import what_holding_more_would_hold_back

        with _LOCK:
            held = _HELD_MB.get(os.path.basename(str(model_path)), 0.0)
        return what_holding_more_would_hold_back(max(1024.0 * float(_projected_model_footprint_gb(model_path)), held))
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as why:
        logger.debug("whether loading %s would hold her work back could not be told: %s", model_path,
                     type(why).__name__)
        return ""


def memory_is_wanted() -> bool:
    """Whether memory is wanted back now. Where neither can be told, it is not."""
    try:
        from core.utils.memory_monitor import get_memory_pressure_snapshot

        if bool(getattr(get_memory_pressure_snapshot(), "warning", False)):
            return True
    except (ImportError, AttributeError, OSError, RuntimeError, ValueError) as why:
        logger.debug("whether the machine is short of memory could not be told: %s", type(why).__name__)
    return hers_puts_off_what_she_does()


def hers_puts_off_what_she_does() -> bool:
    """Whether the memory she holds herself is what puts off all she does in the background. Where it cannot be told,
    it is not."""
    try:
        from core.organism.welfare import welfare_block_reason

        return welfare_block_reason().startswith("welfare_memory_integrity")
    except (ImportError, AttributeError, OSError, RuntimeError, ValueError) as why:
        logger.debug("whether her own memory puts off what she does could not be told: %s", type(why).__name__)
        return False


def not_idle_yet(idle_s: float, *, pressure_idle_s: float, hard_idle_s: float) -> dict[str, Any] | None:
    """Why a model nothing has used for this long is kept; None where it is to be let go."""
    wanted = memory_is_wanted()
    threshold = pressure_idle_s if wanted else hard_idle_s
    if idle_s >= threshold:
        return None
    return {"unloaded": False, "reason": "not_idle_enough", "idle_age_s": round(idle_s, 1), "threshold_s": threshold,
            "under_pressure": wanted}
