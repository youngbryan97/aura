"""Where her code asks her model as she runs, and what came of it: each place, and counts. No words are kept.

Aura, 30 November 2026, of where her model is asked: "which subset ... were actually live versus silently falling back".
The source says where her model can be asked (tools/what_her_model_is_asked_for.py), and nothing said where it was. An ask
counts here as one of these:

    answered   something came back
    nothing    what came back was empty, so what asked went on with something else
    failed     it was refused, or it raised
    cut_off    whatever was waiting for it stopped waiting

One ask can pass through several of her model's ways in, and the outermost counts it. It is put down to the place that
asked: the nearest function outside her model's own machinery, by file and name, as the source map names it. One made
where no such function can be seen, as in a task of that machinery's own, is not counted.

A place that is asked and never gets an answer is one that has only ever fallen back. One that is not here was not asked
while this was kept. Counts are added to what was kept before, so they go on across restarts.
"""
from __future__ import annotations

import asyncio
import functools
import logging
import sys
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping
from contextvars import ContextVar
from pathlib import Path
from typing import Any, TypeVar

from core.runtime.evidence_ancestry import note_model_evidence
from core.runtime.lockdep import checked_lock

logger = logging.getLogger("Aura.WhoAsksHerModel")

__all__ = ["ANSWERED", "CUT_OFF", "FAILED", "KEPT", "NOTHING", "an_ask_of_her_model", "came_to", "forget_for_test",
           "keep_now", "only_fell_back", "so_far"]

ANSWERED, NOTHING, FAILED, CUT_OFF = "answered", "nothing", "failed", "cut_off"
#: Where the counts are kept.
KEPT = "where-her-model-was-asked"
#: How often they are written, in seconds: what a run that is cut off can lose.
KEEPS_EVERY_S = 300.0

_ROOT = Path(__file__).resolve().parents[2]
_HERS = ("core/", "interface/", "skills/", "llm/", "executors/")
#: Her model's own machinery, and what asks it for others. A place here is not the one that asked.
NOT_WHO_ASKED = ("core/brain/llm/", "core/brain/llm_health_router", "core/brain/inference_gate", "core/brain/cognitive_engine",
                 "core/rebuilding/her_model.py", "core/understanding/her_model_between_turns.py",
                 "core/brain/her_unprompted_turn.py", "core/cognition/what_things_are.py",
                 "core/runtime/who_asks_her_model.py")

#: What runs an event loop. ``asyncio/tasks.py`` is not here: ``wait_for`` is between what asks and what it waits for.
_RUNS_HER_LOOP = ("asyncio/events.py", "asyncio/base_events.py", "asyncio/runners.py", "asyncio/unix_events.py")

_F = TypeVar("_F", bound=Callable[..., Awaitable[Any]])
_LOCK = checked_lock("runtime.who_asks_her_model")
#: What has been counted and not yet written, by place and by what came of it.
_NEW: dict[str, Counter[str]] = {}
_WROTE_AT = [time.monotonic()]
#: The task that an ask being counted now is made in. A task of its own starts with its maker's, and it is another task.
_IN: ContextVar[Any] = ContextVar("aura_an_ask_of_her_model", default=None)


@functools.lru_cache(maxsize=4096)
def _file_of(name: str) -> str:
    """A source file of hers by where it is in her code; "" for anybody else's."""
    try:
        return Path(name).resolve().relative_to(_ROOT).as_posix()
    # not a failure: a library's function is not hers, and is not who asked.
    except (ValueError, OSError):
        return ""


def _who_asked() -> str:
    """The nearest function outside her model's own machinery, as the source map names it; "" where there is none.

    It looks no further than what runs her event loop. Past that is what started her, which asked for nothing."""
    frame = sys._getframe(1)
    while frame is not None:
        name = frame.f_code.co_filename.replace("\\", "/")
        if name.endswith(_RUNS_HER_LOOP) or "/uvloop/" in name:
            return ""
        file = _file_of(name)
        if file.startswith(_HERS) and not file.startswith(NOT_WHO_ASKED):
            return f"{file}:{frame.f_code.co_qualname.replace('.<locals>', '')}"
        frame = frame.f_back
    return ""


def came_to(got: Any) -> str:
    """What an ask came to, from what was given back."""
    if isinstance(got, Mapping):
        words = next((got[name] for name in ("text", "content", "response") if name in got), None)
        if isinstance(words, str) and words.strip() and got.get("ok", True) is not False:
            return ANSWERED
        if got.get("ok") is False or got.get("error"):
            return FAILED
        return NOTHING if words is None or not str(words).strip() else ANSWERED
    if got is None:
        return NOTHING
    if isinstance(got, str):
        return ANSWERED if got.strip() else NOTHING
    for name in ("content", "text"):
        if hasattr(got, name):
            return ANSWERED if str(getattr(got, name) or "").strip() else NOTHING
    return ANSWERED


def _note(where: str, what: str) -> None:
    due = False
    with _LOCK:
        _NEW.setdefault(where, Counter())[what] += 1
        if time.monotonic() - _WROTE_AT[0] >= KEEPS_EVERY_S:
            _WROTE_AT[0], due = time.monotonic(), True
    if due:
        keep_now()


def keep_now() -> None:
    """Add what has been counted to what is kept. On her event loop it is written in a thread."""
    from core.runtime.what_she_learned import change

    with _LOCK:
        new = {where: dict(counts) for where, counts in _NEW.items()}
        _NEW.clear()
    if not new:
        return
    now = time.time()

    def added(kept: dict[str, Any]) -> dict[str, Any]:
        places = dict(kept.get("places") or {})
        for where, counts in new.items():
            held = dict(places.get(where) or {"since": now})
            for what, count in counts.items():
                held[what] = int(held.get(what) or 0) + count
            places[where] = {**held, "last": now}
        return {**kept, "since": kept.get("since") or now, "places": places}

    change(KEPT, added)


def so_far() -> dict[str, dict[str, int]]:
    """Each place her model has been asked from, and how often each thing came of it, with what is not yet written."""
    from core.runtime.what_she_learned import recall

    whats = (ANSWERED, NOTHING, FAILED, CUT_OFF)
    kept = (recall(KEPT) or {}).get("places") or {}
    with _LOCK:
        new = {where: dict(counts) for where, counts in _NEW.items()}
    return {where: {what: int((kept.get(where) or {}).get(what) or 0) + int(new.get(where, {}).get(what) or 0)
                    for what in whats} for where in sorted({*kept, *new})}


def only_fell_back(counts: Mapping[str, int]) -> bool:
    """Whether a place was asked from and never got an answer. One that was only ever cut off did not fall back."""
    return not counts.get(ANSWERED) and bool(counts.get(NOTHING) or counts.get(FAILED))


def an_ask_of_her_model(asks: _F) -> _F:  # noqa: UP047 - preserve the runtime Python 3.11 floor
    """Count each ask made through one of her model's ways in."""

    @functools.wraps(asks)
    async def counted(*args: Any, **how: Any) -> Any:
        task = asyncio.current_task()
        where = "" if task is not None and _IN.get() is task else _who_asked()
        if not where:
            got = await asks(*args, **how)
            if came_to(got) == ANSWERED:
                note_model_evidence()
            return got
        inside = _IN.set(task)
        try:
            got = await asks(*args, **how)
        except asyncio.CancelledError:
            _note(where, CUT_OFF)
            raise
        except BaseException:
            _note(where, FAILED)
            raise
        finally:
            _IN.reset(inside)
        outcome = came_to(got)
        if outcome == ANSWERED:
            note_model_evidence()
        _note(where, outcome)
        return got

    return counted  # type: ignore[return-value]


def forget_for_test() -> None:
    with _LOCK:
        _NEW.clear()
        _WROTE_AT[0] = time.monotonic()
