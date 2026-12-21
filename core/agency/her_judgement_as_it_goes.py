"""How what she is doing is going, as she judges it, for any task in which she judges how it stands and looks before
she decides.

A task tells it each judgement she makes of how it stands, as a number (her look at a position, how much of a program
holds, how near a goal a pursuit is), and how unsteady the look that made it was: how far its answer moved as she
looked further. From those alone, with nothing of the task in it, it reads:

 - whether a decision is hard: the look far more unsteady than her looks in this task have been;
 - whether the task surprised her: her judgement fallen since the last by far more than it has fallen in this task;
 - whether it moved further than the task has moved it: either way, by far more than it has moved at one step in
   this task. A reading of the world that moves her judgement so far may be the world, or a misreading of it, and the
   task may read the world again before it acts on it;
 - where the look and the fall stand among this task's, as what is known of how it is going;
 - and whether her last judgement held by this one: fallen by no more than the look that made it was unsteady, or
   than her judgement in this task usually moves. That is the one measure of whatever she did in between, so going on
   and turning aside are judged alike.

"Far more" is the bar her readings by meaning share (STANDS_OUT deviations above the mean), among enough of them for the
bar to be met at all.

At a judgement with time to spare, it puts the moment to her as a pause in what she is doing
(core/agency/in_the_middle_of_something.py), with what stands out as the concern.
"""
from __future__ import annotations

import statistics
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

__all__ = ["HerJudgement", "Reading", "rank", "stands_out", "where_it_fell_furthest"]


def stands_out(value: float, before: list[float]) -> bool:
    """Whether ``value`` stands out above what came before it, by the rule her readings by meaning use: STANDS_OUT
    deviations above their mean. Among n values none can stand further out than the root of n - 1 deviations, so too
    few never do."""
    from core.intent.capability_by_meaning import STANDS_OUT

    if float(len(before)) ** 0.5 < STANDS_OUT:
        return False
    mean = sum(before) / len(before)
    spread = (sum((v - mean) ** 2 for v in before) / len(before)) ** 0.5
    return spread > 0.0 and (value - mean) / spread >= STANDS_OUT


def rank(value: float, before: list[float]) -> float:
    """Where ``value`` stands among ``before``, 0 to 1: the share of them it is above, ties counting half, with as much
    again for not knowing as one more of them would be; a half where there are none."""
    below = sum(1.0 if b < value else 0.5 if b == value else 0.0 for b in before)
    return (below + 0.5) / (len(before) + 1.0)


def where_it_fell_furthest(values: list[float], most: int) -> list[tuple[int, float]]:
    """Of her judgements in a task, in order, the ``most`` steps after which her judgement fell furthest by the next,
    furthest first: each as the step it fell after and how far. Only falls. In a task that came to less than she wanted,
    these are where to look for what went wrong: a fall after a step is a reason to look, not proof that step was the
    mistake, since what lost it may come earlier, or there may have been nothing better."""
    drops = sorted(((values[i] - values[i + 1], i) for i in range(len(values) - 1)), reverse=True)
    return [(at, drop) for drop, at in drops[:most] if drop > 0]


@dataclass(frozen=True)
class Reading:
    """What one judgement says of how the task is going."""

    value: float
    unsteady: float
    fell: float
    hard: bool
    surprise: bool
    known: dict[str, float]
    #: Whether her last judgement held by this one; None where there was none to hold.
    held: bool | None
    cumulative_fall: float = 0.0
    #: Whether it moved, either way, by far more than it has moved at one step in this task.
    moved_far: bool = False


@dataclass
class HerJudgement:
    """Her judgements of one task as it goes."""

    task: str
    #: Which one of its sort it is, so that her plan of it and her pauses in it are of this one.
    instance: str = ""
    unsteadiness: list[float] = field(default_factory=list)
    falls: list[float] = field(default_factory=list)
    last: float | None = None
    #: What she did at the last pause, the judgement she went on with, and how unsteady its look was.
    waiting: tuple[Any, float, float] | None = None
    #: The judgement before the last one read, while that one may still be taken back (``taken_back``).
    _before: float | None = field(default=None, repr=False)
    _can_take_back: bool = field(default=False, init=False, repr=False)

    def as_memory(self) -> dict[str, Any]:
        """Accumulated observations that govern the next decision in the same undertaking."""
        from dataclasses import asdict

        record = {"unsteadiness": list(self.unsteadiness), "falls": list(self.falls), "last": self.last}
        if self.waiting is not None:
            paused, value, unsteady = self.waiting
            if paused.chosen is not None and not paused.told:
                record["waiting"] = {"kind": paused.kind, "what": paused.what, "chosen": asdict(paused.chosen),
                                     "cost_s": paused.cost_s, "took_s": paused.took_s,
                                     "value": value, "unsteady": unsteady}
                if paused.invoked is not None and not paused.invoked.told:
                    call = paused.invoked
                    record["waiting"]["invoked"] = {"kind": call.concern.kind, "way": call.way, "took_s": call.took_s}
        return record

    @classmethod
    def from_memory(cls, task: str, instance: str, data: dict[str, Any]) -> HerJudgement:
        from core.agency.in_the_middle_of_something import Paused
        from core.agency.what_she_does_next import Chosen
        from core.cognition.invoking_herself import Concern, Invoked

        history = cls(task, instance, unsteadiness=list(data["unsteadiness"]), falls=list(data["falls"]), last=data["last"])
        if (held := data.get("waiting")) is not None:
            paused = Paused(task, held["kind"], held["what"], took_s=held["took_s"], cost_s=held["cost_s"],
                            chosen=Chosen(**held["chosen"]))
            if (call := held.get("invoked")) is not None:
                concern = Concern("", call["kind"], task, instance=instance)
                paused.invoked = Invoked(concern, call["way"], None, call["took_s"], None)
            history.waiting = (paused, held["value"], held["unsteady"])
        return history

    def read(self, value: float, unsteady: float) -> Reading:
        """A judgement she has made, read against the rest of this task's; and kept among them."""
        unsteady = abs(float(unsteady))
        fell = (self.last - value) if self.last is not None else 0.0
        accumulated = 0.0
        if fell > 0 and self.falls and self.falls[-1] > 0:
            start = len(self.falls) - 1
            while start > 0 and self.falls[start - 1] > 0:
                start -= 1
            run = fell + sum(self.falls[start:])
            if run > max(unsteady, max(self.falls[:start], default=0.0), max(self.falls[start:])):
                accumulated = run
        held = None
        if self.waiting is not None:
            _paused, judged, unsteady_then = self.waiting
            usual = statistics.median(abs(f) for f in self.falls) if self.falls else 0.0
            held = value >= judged - max(abs(unsteady_then), usual)
        reading = Reading(value, unsteady, fell, stands_out(unsteady, self.unsteadiness),
                          self.last is not None and stands_out(fell, self.falls),
                          {"unsteady": rank(unsteady, self.unsteadiness),
                           "fallen": rank(fell, self.falls) if self.last is not None else 0.5,
                           "cumulative decline": rank(accumulated, self.falls) if accumulated else 0.0}, held,
                          cumulative_fall=accumulated,
                          moved_far=self.last is not None and stands_out(abs(fell), [abs(f) for f in self.falls]))
        self.unsteadiness.append(unsteady)
        if self.last is not None:
            self.falls.append(fell)
        self._before, self.last = self.last, value
        self._can_take_back = True
        return reading

    def taken_back(self) -> None:
        """The last judgement read, taken back: it was made of a world misread, and neither how unsteady its look was
        nor how far it moved belongs among this task's."""
        if not self._can_take_back:
            return
        self._can_take_back = False
        self.unsteadiness.pop()
        if self._before is not None and self.falls:
            self.falls.pop()
        self.last, self._before = self._before, None

    def went_on_with(self, paused: Any, value: float, unsteady: float) -> None:
        """What she did at a pause, and the judgement she went on with: told at the next whether it held."""
        self.waiting = (paused, float(value), abs(float(unsteady)))
        self.last = float(value)

    def concern(self, reading: Reading, *, has_s: float, situation: dict[str, Any] | None = None) -> Any:
        """What stands out in ``reading``, as a concern of hers; None where nothing does."""
        from core.cognition.invoking_herself import Concern

        if not (reading.hard or reading.surprise or reading.cumulative_fall):
            return None
        what = ((f"Her judgement fell by {reading.fell:.0f} since the last, far more than it has in this; "
                 if reading.surprise else "")
                + (f"her look at what she is to decide is unsteady: its answer moved by {reading.unsteady:.0f} as "
                   f"she looked further, far more than her looks in this have."
                   if reading.hard else f"her look says {reading.value:.0f}."))
        if reading.cumulative_fall:
            what = f"Her judgement has fallen by {reading.cumulative_fall:.0f} across successive decisions. {what}"
        kind = "a surprise" if reading.surprise else ("a cumulative decline" if reading.cumulative_fall else "a hard decision")
        return Concern(what=what, kind=kind, task=self.task, instance=self.instance,
                       situation={**dict(situation or {}), "judged": reading.value}, has_s=has_s)

    async def at_a_judgement(self, value: float, unsteady: float, *, has_s: float, of_s: float, situation: str,
                             offered: tuple[Any, ...] = (), put_down: Callable[[], Any] | None = None,
                             holds_her_hands: bool = False, say: Callable[[str], Any] | None = None,
                             details: dict[str, Any] | None = None, then: str = "",
                             confirm: Callable[[Reading], bool] | None = None) -> tuple[Reading, Any]:
        """A judgement she has made, and, with time to spare, what she does at it as a pause in this task: the
        reading, and what she did (core/agency/in_the_middle_of_something.Paused), or None where there was no time
        to spare. What she did at the last is told first whether her judgement held. The task tells this one what it
        went on with (``went_on_with``). ``then`` is what she was about to do next in it: the place she marks where
        she leaves its course. An instrument may reject the provisional reading before it can
        reward the prior decision or open a new pause."""
        from core.agency.in_the_middle_of_something import Pause, at_a_pause, came_of_it
        from core.agency.what_she_does_next import CameOf

        waiting = self.waiting
        reading = self.read(value, unsteady)
        if confirm is not None:
            accepted = False
            try:
                accepted = confirm(reading)
            finally:
                if not accepted:
                    self.taken_back()
            if not accepted:
                return reading, None
        self.waiting = None
        if waiting is not None and reading.held is not None:
            await came_of_it(waiting[0], CameOf(got=1.0 if reading.held else 0.0,
                                                what=f"her judgement {'held' if reading.held else 'fell'}: "
                                                     f"{waiting[1]:.0f} then, {value:.0f} now"))
        if has_s <= 0.0:
            return reading, None
        known = {**reading.known, "spare": max(0.0, min(1.0, has_s / of_s)) if of_s > 0 else 0.0}
        pause = Pause(self.task, situation, has_s=has_s, concern=self.concern(reading, has_s=has_s, situation=details),
                      offered=tuple(offered), known=known, put_down=put_down, holds_her_hands=holds_her_hands,
                      next=then, instance=self.instance)
        return reading, await at_a_pause(pause, say=say)
