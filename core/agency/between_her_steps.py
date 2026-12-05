"""A pause between one step of what she is doing and the next, for anything she does in steps.

She had pauses where a task was a game. Bryan, 29 November 2026: "all of that stuff should work generally. not just with
gaming"; "any intellectual thinking and pursuits should also be able to invoke anything". A step taken is a place where
what she is doing could go on or not, whatever it is, so this is one way of pausing there, and nothing in it knows what
the steps are.

After each step it puts the moment to her as a pause (core/agency/in_the_middle_of_something.py): what she does with it
is hers. A step that did not come back done is what stands out. What she did at one pause is judged by whether the next
step came back done, whatever she did, so going on and turning aside are judged alike.

What she turns to from here can be any part of her, for her own ends or Bryan's (30 November 2026: "use any part of her
capabilities or mind"). For somebody else it may do no more than the work itself may. Until then that was so for Bryan
too. What a step brought back can be anybody's words, and they stay out of her log and stream.
Where somebody waits on the work, the pause is no longer than its longest step has been, and nothing of her own is taken
up in it: that time is theirs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

__all__ = ["InSteps"]

#: The most a skill she turns to from here may do for somebody else, where the work itself says nothing of what it may.
NO_MORE_THAN = "sandboxed_compute"
#: How much of what a step brought back she thinks with, in characters.
SEEN = 2000


@dataclass
class InSteps:
    """Something she is doing in steps."""

    #: What she is doing, as the rest of her mind names it. Never anybody's words.
    task: str
    #: What it is toward, in whatever words it is.
    toward: str = ""
    somebody_waits: bool = False
    #: Whether it is for somebody other than Bryan, as it is where whoever begins it does not say.
    for_somebody_else: bool = True
    no_more_than: str = ""
    done: list[bool] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    _paused: Any = None
    #: A course keeps its own decisions even when another course has the same task name and objective.
    instance: str = field(default_factory=lambda: uuid4().hex, init=False)

    def known(self) -> dict[str, float]:
        """How it is going, from its steps alone: how many came back done, and how many had been taken before."""
        n = len(self.steps)
        return {"steps that came back done": (sum(self.done) + 0.5) / (n + 1.0),
                "steps taken before": (n - len(set(self.steps))) / n if n else 0.0}

    async def finish(self) -> None:
        """Release this course without grading an action whose next step never ran."""
        from core.agency.in_the_middle_of_something import ended

        self._paused = None
        await ended(self.task, None, instance=self.instance)

    async def after(self, step: str, done: bool, brought_back: str, *, has_s: float) -> tuple[str, Any] | None:
        """A step taken, and what she did with the moment after it: the part of her she turned to and what that came
        to, where she turned to one and something came back."""
        from core.agency.in_the_middle_of_something import Pause, at_a_pause, came_of_it
        from core.agency.what_she_does_next import CameOf
        from core.cognition.invoking_herself import Concern

        last, self._paused = self._paused, None
        self.steps.append(step)
        self.done.append(done)
        await came_of_it(last, CameOf(got=1.0 if done else 0.0, what=f"the next step {'came back done' if done else 'did not come back done'}"))
        if has_s <= 0.0:
            return None
        about = Concern(what="\n".join(part for part in (self.toward, f"{step}: {brought_back[:SEEN]}") if part),
                        kind="how it stands" if done else "a step that did not come back done", task=self.task, has_s=has_s,
                        private=True, for_somebody_else=self.for_somebody_else, inquiry=self.toward,
                        no_more_than=(self.no_more_than or NO_MORE_THAN) if self.for_somebody_else else "")
        self._paused = await at_a_pause(Pause(
            self.task, f"{len(self.steps)} steps taken; the last {'came back done' if done else 'did not come back done'}",
            has_s=has_s, instance=self.instance, concern=None if done else about, about=about, known=self.known(),
            next="take the next step",
            somebody_waits=self.somebody_waits, can_be_planned=False))
        invoked = self._paused.invoked
        return (invoked.way, self._paused.found) if invoked is not None and self._paused.found is not None else None
