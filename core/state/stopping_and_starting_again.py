"""Interrupting work so that starting it again is not starting over.

LangGraph makes interrupt and resume first class. The closure asked for the
same, and Aura has both halves apart: a turn can be cancelled (`whose_turn_it_is`)
and a state can be checkpointed (`a_checkpoint_and_its_writes`). What it did
not have is the thing that makes an interrupt useful — a record of WHERE the
work stopped, so the next attempt starts there.

An interrupt without that is a cancellation. The work is gone and the next
attempt repeats it, which is why a long task interrupted near the end costs
the same as one interrupted at the start.

So an interruption carries three things: the checkpoint the work had reached,
what it was about to do, and why it stopped. Resuming restores the first,
hands back the second, and refuses if the reason is one that has not gone
away — resuming into the same wall is how a retry loop is born.

**The record has to outlive the process.** The first version of this kept the
interruptions in a module-level dict, which made the whole module a promise it
could not keep: it said "resume from the checkpoint" while the metadata saying
what was interrupted and what to do next died with the process. The one case
that matters most — the runtime stopped — is exactly the case where a
process-local registry has already been lost by the time anyone asks.

So the registry is a file, written through the gateway, read back on first
use. A store that cannot be read is not fatal: the work is then genuinely
unresumable and saying so is better than crashing the thing that was trying to
recover.
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from core.runtime.lockdep import checked_lock

logger = logging.getLogger("Aura.StoppingAndStartingAgain")

__all__ = [
    "AnInterruption",
    "latest_resumable",
    "WhyItStopped",
    "interrupt",
    "resume",
    "what_was_interrupted",
    "where_it_is_kept",
    "reload_from_disk",
    "forget_everything",
    "MOST_KEPT",
]


class WhyItStopped(StrEnum):
    """Why work stopped, and whether resuming is sensible.

    The distinction is the point. Waiting for a person is resumable the moment
    they answer; running out of budget is resumable only with more budget; a
    refusal is not resumable at all, and pretending otherwise builds a loop.
    """

    ASKED_A_PERSON = "waiting for a person"
    OUT_OF_BUDGET = "out of budget"
    OUT_OF_TIME = "out of time"
    THE_RUNTIME_STOPPED = "the runtime stopped"
    REFUSED = "refused"
    #: Someone took the machine her work was on: it goes on once they have finished with it, or when they say so.
    SOMEONE_CAME = "someone came to the machine"


#: Reasons that do not go away by themselves. Resuming into one of these is
#: resuming into the same wall.
_WILL_NOT_CLEAR: frozenset[WhyItStopped] = frozenset({WhyItStopped.REFUSED})


@dataclass
class AnInterruption:
    """Where the work stopped, what it was about to do, and why."""

    what: str
    why: WhyItStopped
    #: The checkpoint the work had reached. Restoring it is what makes
    #: resuming cheaper than starting over.
    checkpoint: str = ""
    #: What it was about to do. Handed back on resume so the next attempt
    #: does not have to work it out again.
    was_about_to: Any = None
    said: str = ""
    at: float = field(default_factory=lambda: time.time())
    resumed: int = 0
    scope: str = ""

    @property
    def resumable(self) -> bool:
        return self.why not in _WILL_NOT_CLEAR

    def to_dict(self) -> dict[str, Any]:
        return {
            "what": self.what,
            "why": str(self.why),
            "checkpoint": self.checkpoint,
            "was_about_to": self.was_about_to,
            "said": self.said,
            "at": self.at,
            "resumed": self.resumed,
            "scope": self.scope,
            "resumable": self.resumable,
        }

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "AnInterruption | None":
        """Read a record back. None where the reason is no longer a reason.

        A stored ``why`` this build does not recognise means the file was
        written by a version that knew something this one does not, and
        guessing at it would resume work under a rule nobody wrote.
        """
        try:
            why = WhyItStopped(str(row.get("why") or ""))
            at = float(row.get("at") or 0.0)
            resumed = int(row.get("resumed") or 0)
            if not math.isfinite(at) or at < 0 or resumed < 0:
                return None
        # not a failure: the docstring above says it: guessing at a reason nobody wrote
        # would resume work under a rule nobody wrote.
        except (OverflowError, TypeError, ValueError):
            return None
        return cls(
            what=str(row.get("what") or ""),
            why=why,
            checkpoint=str(row.get("checkpoint") or ""),
            was_about_to=row.get("was_about_to"),
            said=str(row.get("said") or ""),
            at=at,
            resumed=resumed,
            scope=str(row.get("scope") or ""),
        )


#: The most interruptions kept. Work that stopped and was never picked up is
#: not evidence of anything after a while, and an unbounded file on the
#: recovery path is a file that eventually stops being readable.
MOST_KEPT = 200

_INTERRUPTED: dict[tuple[str, str], AnInterruption] = {}
_RESUMING: set[tuple[str, str]] = set()
_LOADED = False
_LOCK = checked_lock("stopping_and_starting_again")


def where_it_is_kept() -> Path:
    """The file the registry lives in.

    Under the state root, so a test with its own AURA_STATE_ROOT never reads
    or writes the live one.
    """
    from core.runtime.state_ownership import state_root

    return Path(state_root()) / "interruptions.json"


def _load_if_needed() -> None:
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    path = where_it_is_kept()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    # not a failure: text that is not the JSON this expects is not a record it can
    # read back.
    except FileNotFoundError:
        return
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        # Unreadable is not fatal. The work is unresumable, which is a worse
        # answer than resuming and a much better one than taking down the
        # thing that was trying to recover.
        logger.warning("interruptions could not be read from %s: %s", path, exc)
        return
    rows = raw.get("interrupted") if isinstance(raw, dict) else None
    if not isinstance(rows, list):
        return
    for row in rows:
        if not isinstance(row, dict):
            continue
        one = AnInterruption.from_dict(row)
        if one is not None and one.what:
            _INTERRUPTED[one.scope, one.what] = one
    if _INTERRUPTED:
        logger.info(
            "%d interruption(s) survived the last process", len(_INTERRUPTED)
        )


_GENERATION = 0
_WRITTEN = 0
_WRITE_IDLE = threading.Event()
_WRITE_IDLE.set()


def _snapshot() -> tuple[int, str]:
    """The registry as bytes, and the generation it belongs to.

    Called with the lock held. Does no I/O: an fsync under a lock is how a
    runtime freezes, and lockdep refuses it — correctly, and it caught this
    the first time the write was inside.
    """
    global _GENERATION
    _GENERATION += 1
    kept = sorted(_INTERRUPTED.values(), key=lambda one: one.at)[-MOST_KEPT:]
    payload = {
        "schema": "aura.interruptions.v1",
        "written_at": time.time(),
        "generation": _GENERATION,
        "interrupted": [one.to_dict() for one in kept],
    }
    return _GENERATION, json.dumps(payload, indent=2, sort_keys=True, default=str)


def _write(generation: int, body: str) -> None:
    """Publish snapshots in generation order without holding the registry lock during filesystem I/O."""
    global _WRITTEN
    while True:
        with _LOCK:
            if generation <= _WRITTEN:
                return
            if _WRITE_IDLE.is_set():
                _WRITE_IDLE.clear()
                break
        _WRITE_IDLE.wait()

    published = False
    try:
        from core.governance_context import local_internal_governed_scope
        from core.runtime.file_write_gateway import get_file_write_gateway

        gateway = get_file_write_gateway()
        path = where_it_is_kept()
        # Inside a governed scope, like every other internal maintenance
        # write. Without it the live runtime refuses this as a governance
        # violation and the record of a stop is the thing that goes missing —
        # which is exactly when nobody is watching the log.
        with local_internal_governed_scope(
            "stopping_and_starting_again.write", domain="state_mutation"
        ):
            gateway.ensure_directory(
                path.parent, source="stopping_and_starting_again"
            )
            gateway.write_text(path, body, source="stopping_and_starting_again")
        published = True
    except Exception as exc:  # noqa: BLE001 - recording a stop must not stop anything
        logger.warning("interruptions could not be written down: %s", exc)
    finally:
        with _LOCK:
            if published:
                _WRITTEN = generation
            _WRITE_IDLE.set()


def reload_from_disk() -> int:
    """Read the registry again, discarding what is in memory.

    For a process that starts after another one stopped, and for tests.
    """
    global _LOADED
    with _LOCK:
        _INTERRUPTED.clear()
        _LOADED = False
        _load_if_needed()
        return len(_INTERRUPTED)


def interrupt(
    what: str,
    why: WhyItStopped,
    *,
    checkpoint: str = "",
    was_about_to: Any = None,
    said: str = "",
    scope: str = "",
) -> AnInterruption:
    """Record that this work stopped here.

    Interrupting the same work twice replaces the record: the second stop is
    where it is now, and keeping the first would resume into the past.
    """
    one = AnInterruption(
        what=str(what),
        why=why,
        checkpoint=str(checkpoint),
        was_about_to=was_about_to,
        said=str(said),
        scope=scope,
    )
    with _LOCK:
        _load_if_needed()
        _INTERRUPTED[scope, one.what] = one
        generation, body = _snapshot()
    _write(generation, body)
    logger.info("%s stopped: %s", one.what, one.why)
    return one


def resume(
    what: str, *, channels: Any = None, expected: AnInterruption | None = None, scope: str = "",
) -> tuple[Any, AnInterruption | None]:
    """Pick up the current interruption once, optionally requiring the exact record already observed."""
    key = (scope, str(what))
    with _LOCK:
        _load_if_needed()
        one = _INTERRUPTED.get(key)
        if one is None or key in _RESUMING or (expected is not None and one is not expected):
            return None, None
        if not one.resumable:
            logger.info("%s will not resume: %s", one.what, one.why)
            return None, one
        _RESUMING.add(key)

    try:
        if one.checkpoint and channels is not None:
            try:
                channels.restore(one.checkpoint)
            except Exception as exc:  # noqa: BLE001 — a missing checkpoint is not a crash
                logger.warning("%s could not restore %s: %s", one.what, one.checkpoint, exc)
        with _LOCK:
            if _INTERRUPTED.get(key) is not one:
                return None, None
            one.resumed += 1
            del _INTERRUPTED[key]
            generation, body = _snapshot()
    finally:
        with _LOCK:
            _RESUMING.discard(key)

    _write(generation, body)
    return one.was_about_to, one


def latest_resumable(why: WhyItStopped | None = None, *, scope: str = "") -> AnInterruption | None:
    """The latest resumable work within the supplied scope and reason."""
    with _LOCK:
        _load_if_needed()
        kept = [
            one for key, one in _INTERRUPTED.items()
            if one.scope == scope and key not in _RESUMING and one.resumable and (why is None or one.why == why)
        ]
    return max(kept, key=lambda one: one.at, default=None)


def what_was_interrupted(*, scope: str = "") -> dict[str, Any]:
    """Everything stopped in the supplied scope and not yet picked up."""
    with _LOCK:
        _load_if_needed()
        held = sorted((one for one in _INTERRUPTED.values() if one.scope == scope), key=lambda one: one.what)
        each = {one.what: one.to_dict() for one in held}
        resumable = sum(one.resumable for one in held)
        count = len(held)
    return {
        "interrupted": count,
        "resumable": resumable,
        "kept_at": str(where_it_is_kept()),
        "survives_the_process": True,
        "each": each,
    }


def forget_everything() -> None:
    """For tests. The live runtime never calls this.

    Resets the write watermark too. It did not, and that is a state a test
    cannot recover from by itself: `_WRITTEN` gates every future write, so a
    test that wrote generation 500 left every later test's writes silently
    dropped — `_write` returns without touching disk and without saying so,
    because dropping a stale write is its job.

    The symptom was a test asserting 200 interruptions and reading 0, in one
    random order out of five, in a file where the two tests are eleven apart.
    A helper that claims to forget everything and keeps the counter that
    decides whether anything is written has not forgotten everything.
    """
    global _LOADED, _WRITTEN
    with _LOCK:
        _INTERRUPTED.clear()
        _LOADED = True
        _WRITTEN = 0
        generation, body = _snapshot()
    _write(generation, body)
