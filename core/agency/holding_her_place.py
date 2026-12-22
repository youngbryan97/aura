"""Holding her place: setting what she is doing aside for another thing, keeping in mind that she has, and coming back.

Bryan, 29 November 2026: "You can be doing something. Know youre going to pause. Pause. Keep in mind that youre pausing.
Do the thing you need to do. And then come back ... whatever that cognitive ability is, we should build it and apply
it generally".

What that ability is, as it has been studied. A goal set aside is not held for free: it fades unless it is kept up, and
coming back to it takes time of its own, the resumption lag, which is shorter where the place was marked before leaving
and where something on return points back to it (Altmann and Trafton 2002, "Memory for goals: an activation-based
model"; Trafton, Altmann, Brock and Mintz 2003). Remembering to come back at all, later, is prospective memory: an
intention held until its moment comes (Einstein and McDaniel 1990).

So, for anything she does:

 - before she leaves it, she marks her place: what she was doing, how it stood, what she was about to do next, what
   she is leaving it for, and how long she expects to be away;
 - while she is away, what she set aside is held where the rest of her mind can see it: in her stream, in what she
   knows of anything else she could do (that something waits on her), and her hands stay on it
   (core/runtime/her_hands.py);
 - when she comes back, she takes up her marked place: looks again at what she left, where it can be looked at, says
   what changed, and goes on from what she was about to do. How long she was away beside how long she expected is
   kept, so she knows how long her steps away take;
 - what she puts down to come back to later is kept between one start of hers and the next, and is among what her own
   time could do wherever there is a way of taking it up again.
"""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.agency.what_she_does_next import CameOf, Option
from core.runtime.errors import record_degradation
from core.runtime.lockdep import checked_lock

logger = logging.getLogger("Aura.HoldingHerPlace")

__all__ = ["HerPlace", "away_from", "came_back_to", "how_long_away_takes", "put_down_for_later", "set_aside_for_later",
           "stepping_away", "taken_up_again", "waits_on_her", "ways_of_taking_up", "what_she_holds"]

_RECOVERABLE = (AttributeError, KeyError, LookupError, OSError, RuntimeError, TypeError, ValueError)

COME_BACK = "come_back"


@dataclass
class HerPlace:
    """Her place in something she set aside, as she marked it before she left it."""

    task: str
    stood: str = ""
    #: What she was about to do next.
    next: str = ""
    #: What she is leaving it for.
    to: str = ""
    #: How long she expects to be away, in seconds; 0 where she cannot say.
    expects_s: float = 0.0
    since: float = field(default_factory=lambda: time.time())
    #: Which one of its sort it is, where there can be several at once.
    instance: str = ""
    #: Put down to come back to later, rather than to come back to as soon as the other thing is done.
    later: bool = False
    #: Looks again at what she left, on her return: what changed, in words; "" where nothing did.
    look_again: Callable[[], Awaitable[str]] | None = field(default=None, repr=False, compare=False)

    def says(self) -> str:
        away = f"set aside {time.time() - self.since:.0f} s ago" + (f" for {self.to}" if self.to else "")
        return f"{self.task}, {away}" + (f"; it stood: {self.stood}" if self.stood else "") + (
            f"; next, {self.next}" if self.next else "")

    def as_record(self) -> dict[str, Any]:
        return {k: v for k, v in dataclasses.asdict(self).items() if k != "look_again"}


_LOCK = checked_lock("agency.holding_her_place")
#: What she has stepped away from, the most recent last: each comes back when what she left it for is done.
_AWAY: list[HerPlace] = []
#: What she put down to come back to later.
_LATER: list[HerPlace] = []
#: How things are taken up again, where there is a way: one of its sort by which it is, and any of its sort by "".
_TAKES_UP: dict[tuple[str, str], Callable[[HerPlace], Awaitable[CameOf]]] = {}
#: How long her steps away have taken beside what she expected, by task: seconds away, seconds expected.
_TOOK: dict[str, list[tuple[float, float]]] = {}
_LOADED = [False]
_PATH: list[Path | None] = [None]


def waits_on_her() -> float:
    """How much waits on her, 0 to 1: of n things set aside, n / (n + 1)."""
    with _LOCK:
        _load()
        n = len(_AWAY) + len(_LATER)
    return n / (n + 1.0)


def away_from() -> list[HerPlace]:
    """What she has stepped away from now, the most recent last."""
    with _LOCK:
        return list(_AWAY)


def what_she_holds() -> list[str]:
    """Everything she is holding her place in, as she would say it: what she stepped away from, and what she put down
    to come back to later."""
    with _LOCK:
        _load()
        return ([f"I stepped away from {p.says()}." for p in reversed(_AWAY)]
                + [f"I put down {p.says()}, to come back to." for p in _LATER])


@contextlib.asynccontextmanager
async def stepping_away(place: HerPlace, *, say: Callable[[str], Any] | None = None) -> AsyncIterator[HerPlace]:
    """Within it she is away from ``place.task``, held where the rest of her mind can see it. On her return she takes
    up her marked place, and says so where ``say`` is given."""
    with _LOCK:
        _AWAY.append(place)
    _publish("set aside", place)
    if say is not None:
        say(f"I'm setting {place.task} aside to {place.to}." + (f" When I come back, I'll {place.next}." if place.next else ""))
    began = time.monotonic()
    back = False
    try:
        yield place
        back = True
    finally:
        with _LOCK:
            if place in _AWAY:
                _AWAY.remove(place)
        _note_took(place.task, time.monotonic() - began, place.expects_s)
    if back:
        await came_back_to(place, say=say)


async def came_back_to(place: HerPlace, *, say: Callable[[str], Any] | None = None) -> str:
    """Her marked place taken up again: what she left looked at again, where it can be, and what changed said. What
    changed, in words; "" where nothing did or it cannot be looked at."""
    changed = ""
    if place.look_again is not None:
        try:
            changed = str(await place.look_again() or "").strip()
        # not a failure: what cannot be looked at again is gone on with from where she marked it.
        except _RECOVERABLE as exc:
            logger.info("what she left in %s was not looked at again: %s", place.task, str(exc)[:200])
    _publish("came back to", place, changed)
    if say is not None:
        say(f"Back to {place.task}" + (f": {changed.rstrip('.')}" if changed else "")
            + (f". I was about to {place.next}." if place.next else "."))
    return changed


def _note_took(task: str, away_s: float, expected_s: float) -> None:
    with _LOCK:
        _TOOK[task] = [*_TOOK.get(task, [])[-19:], (round(away_s, 2), round(expected_s, 2))]


def how_long_away_takes(task: str) -> list[tuple[float, float]]:
    """Her steps away from ``task`` so far: how long each took, and how long she expected."""
    with _LOCK:
        return list(_TOOK.get(task, []))


# ── what she put down to come back to ───────────────────────────────────────────────────────────────────────────────

def ways_of_taking_up(task: str, take_up: Callable[[HerPlace], Awaitable[CameOf]], *, instance: str = "") -> None:
    """A sort of thing she can be doing, or one of its sort, says how it is taken up again from a place she marked in
    it. A way bound to one is never used for another; one for the sort is used where the one has none of its own, as
    after a restart."""
    _TAKES_UP[task, instance] = take_up


def _way_of_taking_up(place: HerPlace) -> Callable[[HerPlace], Awaitable[CameOf]] | None:
    return _TAKES_UP.get((place.task, place.instance)) or (_TAKES_UP.get((place.task, "")) if place.instance else None)


def set_aside_for_later(place: HerPlace, *, say: Callable[[str], Any] | None = None) -> None:
    """``place`` put down to come back to later: kept, said, and among what her own time could do where there is a
    way of taking it up."""
    place.later = True
    with _LOCK:
        _load()
        _LATER[:] = [p for p in _LATER if (p.task, p.instance) != (place.task, place.instance)] + [place]
    _keep()
    _publish("put down to come back to", place)
    if say is not None:
        say(f"I'm putting {place.task} down to come back to" + (f"; I'll {place.next} when I do." if place.next else "."))


def taken_up_again(task: str, instance: str = "") -> HerPlace | None:
    """Her place in this one ``task``, where she had put it down to come back to: no longer waiting once taken up."""
    with _LOCK:
        _load()
        held = next((p for p in _LATER if (p.task, p.instance) == (task, instance)), None)
        if held is not None:
            _LATER.remove(held)
    if held is not None:
        _keep()
    return held


def put_down_for_later() -> list[Option]:
    """What she put down to come back to, as things her own time could do: each where there is a way of taking it up
    again, known by how long it has waited."""
    out = []
    with _LOCK:
        _load()
        held = list(_LATER)
    for place in held:
        take_up = _way_of_taking_up(place)
        if take_up is None:
            continue
        waited = max(0.0, time.time() - place.since)

        async def does(place: HerPlace = place, take_up: Callable[[HerPlace], Awaitable[CameOf]] = take_up) -> CameOf:
            if taken_up_again(place.task, place.instance) is None:
                return CameOf(put_down=True, what="it was taken up already")
            await came_back_to(place)
            return await take_up(place)

        out.append(Option(f"{COME_BACK}:{place.task}" + (f":{place.instance}" if place.instance else ""), COME_BACK, f"come back to {place.task}", place.says(),
                          known={"waited": waited / (waited + max(1.0, place.expects_s))},
                          cost_s=place.expects_s or 60.0, does=does))
    return out


# ── kept ────────────────────────────────────────────────────────────────────────────────────────────────────────────

def _where() -> Path:
    if _PATH[0] is None:
        from core.runtime.state_ownership import state_root

        _PATH[0] = Path(state_root()) / "data" / "agency" / "what_she_set_aside.json"
    return _PATH[0]


def _load() -> None:
    if _LOADED[0]:
        return
    _LOADED[0] = True
    path = _where()
    if not path.is_file():
        return
    try:
        kept = json.loads(path.read_text(encoding="utf-8"))
        fields = {f.name for f in dataclasses.fields(HerPlace)} - {"look_again"}
        _LATER[:] = [HerPlace(**{k: v for k, v in dict(row).items() if k in fields}) for row in kept.get("later") or []]
    except (OSError, ValueError, TypeError) as exc:
        record_degradation("holding_her_place", exc, severity="warning", action="what she put down to come back to is not held")


def _keep() -> None:
    from core.rebuilding.her_build_writes import governed

    with _LOCK:
        kept = {"later": [p.as_record() for p in _LATER]}

    def write() -> None:
        try:
            governed("ensure_directory", _where().parent, source="agency.holding_her_place")
            governed("write_text", _where(), json.dumps(kept), source="agency.holding_her_place")
        except _RECOVERABLE as exc:
            record_degradation("holding_her_place", exc, severity="info", action="what she put down is not kept this time")

    try:
        asyncio.get_running_loop().run_in_executor(None, write)
    except RuntimeError:
        write()


def _publish(what: str, place: HerPlace, changed: str = "") -> None:
    from core.cognition.a_decision_asked_of_her_mind import _publish as into_the_stream

    into_the_stream("holding_her_place", {"schema": "aura.her_place.v1", "what": what, "task": place.task,
                                          "stood": place.stood[:300], "next": place.next[:200], "to": place.to[:200],
                                          "changed": changed[:300], "holds": what_she_holds()[:8]},
                    f"{what} {place.task}")


def reset_for_test(path: Path | None = None) -> None:
    with _LOCK:
        _AWAY.clear()
        _LATER.clear()
        _TAKES_UP.clear()
        _TOOK.clear()
        _LOADED[0] = path is None
        _PATH[0] = path
