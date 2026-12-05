"""In the middle of something: at each pause in whatever she is doing, what she does next is hers.

Bryan, 29 November 2026: "the goal is her independently autonomously invoking herself. Not me prompting or asking. Her
own developed intent. Just like I can be stuck playing a video game and independently decide to pause and look
something up. Or build something. Or get bored and go do something. Or improve a skill ... Totally driven by my own
whims and state ... The ask is direction. Anything outside of that is freedom and agency"; "Not just frustration,
boredom, or curiosity. Everything"; "Another part is for Aura to plan and strategize and consider what she may need to
do and where to go and what part of herself to invoke WHILE she's doing the task as well."

A task at a pause, a place where it could go on or not (her turn in a game, a step done in a pursuit), says so: what it
is, how it stands, how many seconds she can spare there without harm to it, what if anything stands out in it, the ways
it offers bound to where it is, what it reads of how it is going, and whether it is hers to put down.

What she could do then:
 - go on with it;
 - turn to a part of herself for it, which part a decision of her whole mind (core/cognition/invoking_herself.py);
 - think over how she goes about it, and make or change her plan (core/cognition/how_she_goes_about_it.py);
 - take up something of her own while it waits, of what her own time has to do, where it fits the time she can spare;
 - and, where it is hers and owed to nobody, and she is unlike herself, put it down.

Which of them she does is chosen by what she has learned each comes to (core/agency/what_she_does_next.py, a store of
its own), from what is known of each then: what the task reads of how it is going, whether it fits her time, whether her
plan expects it, and her whole state, every dimension as far from her usual as it is (core/agency/as_she_is_now.py).
Nothing names a drive for an act. What each part of her state is worth to each act is learned from what came of it.

What came of it is said by the task at its next pause, by one measure whatever was done, so going on and turning aside
are judged alike. A plan is judged by what the task came to in the end, and putting a thing down by what she did next.

Whatever she takes up meanwhile is done with her hands still on what waits (core/runtime/her_hands.py).
"""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import math
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.agency.what_she_does_next import REST, CameOf, Chosen, Option, WhatSheDoesNext
from core.runtime.errors import record_degradation
from core.runtime.lockdep import checked_lock

logger = logging.getLogger("Aura.InTheMiddleOfSomething")

__all__ = ["GO_ON", "MEANWHILE", "PUT_DOWN", "THINK_OVER", "TURN_TO", "Pause", "Paused", "at_a_pause", "came_of_it",
           "ended", "get_chooser", "reset_for_test", "what_came_next"]

GO_ON = "go_on"
TURN_TO = "turn_to_herself"
THINK_OVER = "think_it_over"
MEANWHILE = "meanwhile"
PUT_DOWN = "put_it_down"

_RECOVERABLE = (AttributeError, KeyError, LookupError, OSError, RuntimeError, TypeError, ValueError)


@dataclass(frozen=True)
class Pause:
    """A place in what she is doing where it could go on or not, as the task says it."""

    #: What she is doing, as she names it to the rest of her mind: the sort of thing it is.
    task: str
    #: How it stands, in words.
    situation: str
    #: How many seconds she can spare here without harm to it.
    has_s: float
    #: Which one of its sort it is, where there can be several at once.
    instance: str = ""
    #: What stands out in it, where something does.
    concern: Any = None
    #: What she is thinking about in it where nothing stands out. Without it, how it stands is what there is to think of.
    about: Any = None
    #: Whether somebody waits on it. Its time is theirs then, and nothing of her own is taken up meanwhile.
    somebody_waits: bool = False
    #: Whether how she goes about it can be planned. A plan is kept by the task and which one of its sort it is. So it
    #: cannot where the task covers something else each time and which one it is is not said.
    can_be_planned: bool = True
    #: The ways it offers, bound to where it is (core/cognition/invoking_herself.AWay).
    offered: tuple[Any, ...] = ()
    #: What it reads of how it is going, each 0 to 1.
    known: Mapping[str, float] = field(default_factory=dict)
    #: How it is put down, where it is hers to put down; None where it is owed to somebody.
    put_down: Callable[[], Any] | None = None
    #: Whether it holds her hands on the desktop while it waits.
    holds_her_hands: bool = False
    #: What she was about to do next in it: the place she marks before she leaves it (core/agency/holding_her_place.py).
    next: str = ""
    #: Looks again at it on her return: what changed, in words.
    look_again: Callable[[], Awaitable[str]] | None = None
    #: How it is taken up again from her marked place, where it can be put down to come back to later.
    take_up: Callable[[Any], Awaitable[CameOf]] | None = None


@dataclass
class Paused:
    """What she did at a pause, and what came back of it."""

    task: str
    kind: str
    what: str
    found: Any = None
    invoked: Any = None
    plan: Any = None
    took_s: float = 0.0
    cost_s: float = 0.0
    chosen: Chosen | None = field(default=None, repr=False)
    #: Whether what came of it has been told. It is counted once.
    told: bool = field(default=False, repr=False)

    @property
    def put_it_down(self) -> bool:
        return self.kind == PUT_DOWN

    @property
    def stepped_away(self) -> bool:
        """Whether she went off to something else while it waited, and is back."""
        return self.kind.startswith(MEANWHILE)


_CHOOSER: WhatSheDoesNext | None = globals().get("_CHOOSER")
_LOCK = checked_lock("agency.in_the_middle_of_something")
#: Plans she made, by which task, to be judged by what it came to: the choice, what it took, and whether one was made.
#: This, and how many pauses it has come to, are of one task and not of its sort: each is the sort and which of it.
_UNTIL_THE_END: dict[tuple[str, str], list[tuple[Chosen, float, bool]]] = globals().get("_UNTIL_THE_END", {})
#: What she put down, to be judged by what she did next.
_PUT_DOWN_FOR: list[tuple[Chosen, float]] = globals().get("_PUT_DOWN_FOR", [])
#: How many pauses each task has come to, and at which she last made her plan of it.
_PAUSES: dict[tuple[str, str], int] = globals().get("_PAUSES", {})
_PLANNED_AT: dict[tuple[str, str], int] = globals().get("_PLANNED_AT", {})


def get_chooser() -> WhatSheDoesNext:
    """What she has learned of what she does in the middle of something: kept apart from her own time's, since an act
    taken up with something waiting is not the same act done with nothing waiting."""
    global _CHOOSER
    with _LOCK:
        if _CHOOSER is None:
            from core.runtime.state_ownership import state_root

            _CHOOSER = WhatSheDoesNext(Path(state_root()) / "data" / "agency" / "in_the_middle_of_something.json")
        return _CHOOSER


def keep_the_undertaking(task: str, instance: str) -> dict[str, Any]:
    """State carried by any undertaking with a durable checkpoint."""
    from core.cognition.how_she_goes_about_it import plan_of
    from core.cognition.invoking_herself import outcomes_in_undertaking

    key = (task, instance)
    plan = plan_of(*key)
    return {"pauses": _PAUSES.get(key, 0), "planned_at": _PLANNED_AT.get(key, -1),
            "plan": dataclasses.asdict(plan) if plan is not None else None,
            "capability_outcomes": outcomes_in_undertaking(*key),
            "awaiting_outcome": [[dataclasses.asdict(chosen), cost, made]
                                  for chosen, cost, made in _UNTIL_THE_END.get(key, ())]}


def return_to_the_undertaking(task: str, instance: str, data: dict[str, Any]) -> None:
    """Attach durable decisions to their original task before its executive runs again."""
    from core.cognition.how_she_goes_about_it import Plan, return_to_plan
    from core.cognition.invoking_herself import restore_undertaking_outcomes

    if not instance or not data:
        return
    key = (task, instance)
    plan = data.get("plan")
    awaiting = [(Chosen(**chosen), float(cost), bool(made)) for chosen, cost, made in data["awaiting_outcome"]]
    if plan is not None:
        return_to_plan(*key, Plan(**plan))
    _PAUSES.setdefault(key, int(data["pauses"]))
    _PLANNED_AT.setdefault(key, int(data["planned_at"]))
    _UNTIL_THE_END.setdefault(key, awaiting)
    restore_undertaking_outcomes(*key, data.get("capability_outcomes") or {})


async def _nothing() -> CameOf:
    return CameOf()


def _meanwhile(has_s: float) -> list[Option]:
    """What her own time had to do when it last looked, that would fit the seconds she can spare."""
    from core.agency.her_own_time import get_her_own_time

    return [o for o in get_her_own_time().there_was()
            if o.does is not None and o.kind != REST and 0.0 < o.cost_s <= has_s]


def _options(pause: Pause, state: Mapping[str, float], *, unlike: bool) -> list[Option]:
    from core.agency.holding_her_place import waits_on_her
    from core.cognition.how_she_goes_about_it import plan_of

    this = (pause.task, pause.instance)
    plan = plan_of(*this)
    # What she already holds her place in is known of everything she could do: how much else waits on her.
    known = {**{k: max(0.0, min(1.0, float(v))) for k, v in pause.known.items()}, "waits on her": waits_on_her()}
    since = _PAUSES.get(this, 0) - _PLANNED_AT.get(this, -1) if plan is not None else None
    planning = {"has a plan": 1.0 if plan is not None else 0.0,
                "since her plan": 1.0 if since is None else since / (since + 1.0)}
    expects = 1.0 if plan is not None and (plan.needs or plan.helped_before) else 0.0
    out = [Option(GO_ON, GO_ON, f"go on with {pause.task}", "it is what she is doing", known=dict(known),
                  drives=dict(state), cost_s=0.0, does=_nothing)]
    if pause.has_s > 0.0:
        out.append(Option(TURN_TO, TURN_TO, f"turn to a part of herself for {pause.task}",
                          pause.concern.kind if pause.concern is not None else "how it stands",
                          known={**known, "stands out": 1.0 if pause.concern is not None else 0.0, "planned": expects},
                          drives=dict(state), cost_s=pause.has_s, does=_nothing))
        if pause.can_be_planned:
            out.append(Option(THINK_OVER, THINK_OVER, f"think over how she goes about {pause.task}", "her plan of it",
                              known={**known, **planning}, drives=dict(state), cost_s=pause.has_s, does=_nothing))
        for other in () if pause.somebody_waits else _meanwhile(pause.has_s):
            out.append(dataclasses.replace(
                other, id=f"{MEANWHILE}:{other.id}", kind=f"{MEANWHILE} {other.kind}", owed=False,
                known={**dict(other.known), "fits": 1.0 - other.cost_s / pause.has_s}, drives=dict(state)))
    # Putting down what is hers, and owed to nobody, is open to her where she is unlike herself: what she does
    # otherwise, at any pause of anything, is not to leave it, but what she leaves it for is hers.
    if pause.put_down is not None and unlike:
        out.append(Option(PUT_DOWN, PUT_DOWN, f"put {pause.task} down", "she is unlike herself", known=dict(known),
                          drives=dict(state), cost_s=0.0, does=_nothing))
    return out


async def at_a_pause(pause: Pause, *, say: Callable[[str], Any] | None = None) -> Paused:
    """What she does at ``pause``, done within the seconds she can spare there; what came back of it, for the task to
    take up and to say at its next pause what it came to (``came_of_it``)."""
    from core.agency.as_she_is_now import as_she_is_now, unlike_herself
    from core.agency.holding_her_place import (
        HerPlace,
        set_aside_for_later,
        stepping_away,
        ways_of_taking_up,
    )
    from core.runtime.her_hands import turned_aside_from

    began = time.monotonic()
    this = (pause.task, pause.instance)
    _PAUSES[this] = _PAUSES.get(this, 0) + 1
    try:
        state = await asyncio.to_thread(as_she_is_now)
        options = _options(pause, state, unlike=unlike_herself())
        # There is no resting at a pause: going on is one of the acts, and is learned from as the others are.
        picked = await asyncio.to_thread(lambda: get_chooser().choose(options, can_rest=False))
    except _RECOVERABLE as exc:
        record_degradation("in_the_middle_of_something", exc, severity="info", action="she goes on with what she is doing")
        return Paused(pause.task, GO_ON, f"go on with {pause.task}")
    if picked is None:
        return Paused(pause.task, GO_ON, f"go on with {pause.task}")
    option, chosen = picked
    paused = Paused(pause.task, option.kind, option.what, chosen=chosen, cost_s=option.cost_s)
    if option.kind == GO_ON:
        return paused
    place = HerPlace(pause.task, stood=pause.situation, next=pause.next, to=option.what[:1].lower() + option.what[1:],
                     expects_s=min(option.cost_s, pause.has_s), look_again=pause.look_again, instance=pause.instance)
    if option.kind == PUT_DOWN:
        if pause.take_up is not None:
            ways_of_taking_up(pause.task, pause.take_up, instance=pause.instance)
            set_aside_for_later(place, say=say)
        elif say is not None:
            say(f"I'm putting {pause.task} down.")
        pause.put_down()  # type: ignore[misc]
        _PUT_DOWN_FOR.append((chosen, option.cost_s))
        return paused
    left = pause.has_s - (time.monotonic() - began)
    if left <= 0.0:
        paused.kind = GO_ON
        return paused
    aside = turned_aside_from(pause.task) if pause.holds_her_hands else contextlib.nullcontext()
    started = time.monotonic()
    # She marks her place before she leaves its course, holds it while she is away, and takes it up on her return;
    # going off to something else is said, and stopping to think for it is not.
    with aside:
        async with stepping_away(place, say=say if option.kind.startswith(MEANWHILE) else None):
            if option.kind == TURN_TO:
                paused.invoked = await _turned_to_herself(pause, left, say)
                paused.found = getattr(paused.invoked, "found", None)
            elif option.kind == THINK_OVER:
                paused.plan = await _thought_over(pause, left, say)
                _UNTIL_THE_END.setdefault(this, []).append((chosen, option.cost_s, paused.plan is not None))
                if paused.plan is not None:
                    _PLANNED_AT[this] = _PAUSES[this]
            else:
                came = await _taken_up_meanwhile(pause, option, left)
                paused.took_s = time.monotonic() - started
                await asyncio.to_thread(_learned, chosen, dataclasses.replace(came, seconds=came.seconds or paused.took_s),
                                        option.cost_s)
    paused.took_s = time.monotonic() - started
    return paused


def _thinking_of(pause: Pause) -> Any:
    """What she thinks about there, as this one of its sort: what stands out in it, what it is about, or how it stands."""
    from core.cognition.invoking_herself import Concern

    concern = pause.concern or pause.about or Concern(pause.situation, "how it stands", pause.task)
    return dataclasses.replace(concern, instance=concern.instance or pause.instance)


async def _turned_to_herself(pause: Pause, left: float, say: Callable[[str], Any] | None) -> Any:
    from core.cognition.invoking_herself import invoked
    from core.understanding.asking_him import asks_him

    concern = _thinking_of(pause)
    return await invoked(dataclasses.replace(concern, has_s=left, hold=concern.hold or asks_him(concern)),
                         offered=tuple(pause.offered), say=say)


async def _thought_over(pause: Pause, left: float, say: Callable[[str], Any] | None) -> Any:
    from core.cognition.how_she_goes_about_it import think_over

    concern = _thinking_of(pause)
    try:
        return await asyncio.wait_for(think_over(dataclasses.replace(concern, has_s=left), tuple(pause.offered),
                                                 situation=pause.situation, say=say), timeout=left)
    except TimeoutError:
        logger.info("her plan of %s was not made in the %.0f s she could spare", pause.task, left)
        return None
    # If the decision cannot be computed now, leave the previous record in place.
    except _RECOVERABLE as exc:
        logger.info("her plan of %s was not made: %s", pause.task, str(exc)[:200])
        return None


async def _taken_up_meanwhile(pause: Pause, option: Option, left: float) -> CameOf:
    assert option.does is not None
    try:
        return await asyncio.wait_for(option.does(), timeout=left)
    except TimeoutError:
        return CameOf(got=0.0, what=f"it was not done in the {left:.0f} s she could spare")
    except _RECOVERABLE as exc:
        record_degradation("in_the_middle_of_something", exc, severity="info", action=f"what she took up broke off: {option.what[:80]}")
        return CameOf(got=0.0, what=f"it broke off: {type(exc).__name__}: {exc}"[:200])


def _learned(chosen: Chosen, came: CameOf, cost_s: float) -> float | None:
    chooser = get_chooser()
    reward = chooser.learn(chosen, came, cost_s=cost_s)
    try:
        chooser.keep()
    except _RECOVERABLE as exc:
        record_degradation("in_the_middle_of_something", exc, severity="info", action="what she learned is not kept this time")
    logger.info("what came of %s in the middle of something (%s): %s", chosen.kind,
                "put down" if reward is None else f"{reward:+.2f}", came.what[:200] or "nothing that can be seen")
    return reward


async def came_of_it(paused: Paused | None, came: CameOf) -> None:
    """What the task, at its next pause, says came of what she did at the last: by one measure, whatever she did."""
    if paused is None or paused.told or paused.chosen is None or paused.kind not in {GO_ON, TURN_TO}:
        return
    paused.told = True
    if paused.kind == TURN_TO and paused.invoked is not None:
        from core.cognition.invoking_herself import came_of

        came_of(paused.invoked, came.got >= 0.5)
    await asyncio.to_thread(_learned, paused.chosen, dataclasses.replace(came, seconds=came.seconds or paused.took_s),
                            paused.cost_s)


async def ended(task: str, worth: float | None, what: str = "", *, instance: str = "") -> None:
    """What this one ``task`` came to in the end, from -1 to 1 where it can be said: what the plans she made of it came
    to. Others of its sort go on as they are."""
    from core.cognition.how_she_goes_about_it import over
    from core.cognition.invoking_herself import close_undertaking_outcomes

    held = _UNTIL_THE_END.pop((task, instance), [])
    _PAUSES.pop((task, instance), None)
    _PLANNED_AT.pop((task, instance), None)
    over(task, instance)
    close_undertaking_outcomes(task, instance)
    for chosen, cost_s, made in held:
        await asyncio.to_thread(_learned, chosen, CameOf(got=1.0 if made else 0.0, worth=worth, what=what), cost_s)


def what_came_next(reward: float | None) -> None:
    """What she did next, on her own time, after putting something down: what putting it down came to. Not on the
    event loop."""
    if reward is None or not math.isfinite(reward):
        return
    while _PUT_DOWN_FOR:
        chosen, cost_s = _PUT_DOWN_FOR.pop(0)
        _learned(chosen, CameOf(got=(1.0 + max(-1.0, min(1.0, reward))) / 2.0, what="what she did next came to that"), cost_s)


def reset_for_test(chooser: WhatSheDoesNext | None = None) -> None:
    global _CHOOSER
    with _LOCK:
        _CHOOSER = chooser
    _UNTIL_THE_END.clear()
    _PUT_DOWN_FOR.clear()
    _PAUSES.clear()
    _PLANNED_AT.clear()
