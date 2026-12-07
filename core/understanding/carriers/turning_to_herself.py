"""What she said she would do, where it is none of the kinds of work she has a way of carrying out.

Her reply is read for what it undertakes (core/understanding/what_she_says_she_does.py), and what it undertakes is begun.
Until 29 November 2026 that was so of four kinds: a program, a change to one, things found, a document read. Anything
else she said she would do was read, logged as "not hers to begin from here", and dropped. Bryan: "IF Aura says 'I'm
going to look into that' ... autonomously come back and follow up without being prompted. And I mean to build that not
as a specific 'talk, research, and come back' module. I mean granting Aura the GENERAL autonomy and capability".

So it is carried out by whatever in her addresses it. Which of her skills and her ways of thinking that is, her whole
mind decides (core/cognition/invoking_herself.py). Where it takes several steps, each is turned to a part of her once what
it goes on from is done, and all of them are what she said she would do (core/understanding/steps_of_a_promise.py).
Where one does not come back done, the next try leaves out what has been tried for it, and what each came to is learned
from. It is a request of hers like any other: kept across a restart, gone on with after one, and what it comes to is
told in the conversation.

What it is for her or for Bryan has his standing yes, and she does it with any part of herself: his screen, the system
and what is outside the Mac, among them. For somebody else who asks, she may do no more than a turn may when a file was asked for.

An act beyond that is held for Bryan, exactly as she would do it, and is not done unless he says so of that act at the
Mac (core/understanding/acts_held.py). So is one that would go into a device or network she has not been let into, or
that nothing can tell. While one waits, the request does too: she turns to nothing else for it. Her Will and her permissions
still decide on all of it. Her log and her stream are told only that there was something she had said she would do.

From 29 to 30 November 2026 what she did for Bryan was held to files too, unless every word of it was his own typing.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from typing import Any

from core.runtime.tool_result_contracts import tool_requires_reconciliation
from core.understanding.acts_held import HeldAct, get_acts_held
from core.understanding.carrying_out import BY_THE_TURN, CameTo, Tell
from core.understanding.requests_of_her import HERSELF, Request, Step, get_requests_of_her
from core.understanding.steps_of_a_promise import (
    BEGUN,
    DONE,
    MAY_BE_DONE,
    OPEN,
    WAITS,
    as_parts,
    can_be_taken,
    pick_up_from,
    steps_of,
    what_she_undertakes,
)
from core.understanding.workbench import this_work

logger = logging.getLogger("Aura.Understanding.HerWord")

__all__ = ["do_what_she_said"]

#: What she is doing, as the rest of her mind knows it.
TASK = "what she said she would do"
#: How long one part of her may take at it, in seconds. Nobody waits on it, and it gives way to whoever speaks.
HAS_S = 600.0
#: The most a skill may do at it for somebody else (core/skills/action_scope.py): write what she makes, and nothing on
#: somebody's desktop, outside the machine or beyond her own.
NO_MORE_THAN = "read_write_artifacts"
#: How a try is named by what she turned to.
TURNED_TO = "she turned to "
#: How much of what a step came back with is kept, for what goes on from it and for what she tells them, in characters.
SAYS = 1600


def _came_back(found: Any) -> tuple[bool, str]:
    """Whether what she turned to came back done, by its own word for it, and what it says."""
    from core.brain.inference_gate import _what_a_tool_returned
    from core.brain.llm.her_steps import came_back_done
    from core.cognition.worked_apart import Worked

    says = _what_a_tool_returned(found)
    if isinstance(found, Worked):
        return bool(found.answer.strip()), says
    return came_back_done(found) and bool(says), says


def _of(request: Request, step: Step) -> str:
    """One step of it as she thinks of it: what it is, what those it goes on from came back with, and what was said."""
    # Of her own, it is what she was thinking about, and nobody said it.
    said = request.whole if request.conversation == HERSELF else f"They said: {request.whole}"
    if request.theirs:
        said = f"Before it, they had said: {'; '.join(request.theirs)}\n{said}"
    if not step.do:
        return said
    came = "".join(f"\nWhat came of “{request.steps[before].do}”: {request.steps[before].says}" for before in step.goes_on_from)
    whose = "they asked her for" if request.effect in BY_THE_TURN else "she said she would do"
    return f"{step.do}{came}\nThis is one step of what {whose}. {said}"


def _to_be_done(request: Request, step: Step) -> str:
    """Read the step or its admitted request, with self-directed work kept distinct."""
    said = request.whole
    if step.do or request.conversation != HERSELF:
        return step.do or said
    return " and ".join(what_she_undertakes(said, hers=True)) or said


async def _take(request: Request, step: Step) -> None:
    """Take one step: turn to one part of herself for it, and keep how it then stands."""
    from core.cognition.invoking_herself import Concern, came_of, invoked
    from core.skills.action_scope import within_scope
    from core.understanding.her_model_between_turns import nobody_waiting

    ledger = get_requests_of_her()

    async def begins(_skill: str, does: str) -> None:
        step.stands, step.reaches = BEGUN, not within_scope(does, NO_MORE_THAN)
        await ledger.changed(request)

    async def hold(skill: str, params: Mapping[str, Any], what_for: str, scope: str, into: tuple[Any, ...]) -> HeldAct | None:
        return await get_acts_held().hold(skill, params, what_for=what_for, scope=scope, request_id=request.id, into=into)

    await nobody_waiting()
    # Only the original admitted request can establish arguments here.
    # A promise in her reply or a later correction cannot fill this contract.
    observed_request = request.said if (
        request.conversation != HERSELF and request.effect in BY_THE_TURN and request.his
        and not (step.do or request.added or request.theirs)
    ) else ""
    concern = Concern(what=_of(request, step), kind="something she said she would do", task=TASK, instance=request.id, has_s=HAS_S,
                      to_do=await asyncio.to_thread(_to_be_done, request, step),
                      private=True, for_somebody_else=not request.his, no_more_than="" if request.his else NO_MORE_THAN,
                      hold=hold, begins=begins, inquiry=request.whole, skill_arguments=step.skill_arguments,
                      observed_request=observed_request)
    turned = await invoked(concern, leaving_out=frozenset(step.tried))
    if turned is None:
        step.stands, step.says = OPEN, ("no executable capability was established for this step"
                                      if not step.tried else "no untried capability was established for this step")
    elif isinstance(turned.found, HeldAct):
        # Nothing has come of it, so nothing is told of it yet. It was the way she turned to, and it waits.
        step.way = turned.way
        step.stands, step.says = WAITS, f"{turned.found.skill} waits for their word, on its card with the code {turned.found.code}"
        logger.info("Request %s: %s waits for their word.", request.id, turned.way)
    else:
        step.way = turned.way
        done, says = _came_back(turned.found)
        if tool_requires_reconciliation(turned.found) or (
            turned.found is None and step.stands == BEGUN and step.reaches
        ):
            # It ran out of time or broke off. What it was to do outside may have been done by then, and another way
            # would do it again.
            step.stands, step.says = MAY_BE_DONE, ""
        else:
            came_of(turned, done)
            if done:
                step.stands, step.says = DONE, says[:SAYS]
            else:
                step.stands, step.says = OPEN, ""
                step.tried.append(turned.way)
        logger.info("Request %s: she turned to %s, and it %s.", request.id, turned.way,
                    "came back done" if done else "did not come back done")
    await ledger.changed(request)


async def do_what_she_said(request: Request, tell: Tell) -> CameTo:
    """Each step of it that can be taken, taken once, by whatever part of her addresses it; and how all of them stand."""
    waits = await asyncio.to_thread(get_acts_held().for_request, request.id) is not None
    if not request.steps:
        request.steps = await steps_of(request)
    pick_up_from(request.steps, waiting=waits)
    taken: list[Step] = []
    # What waits for his word has the rest wait with it, so that an act he is asked about is never done another way.
    while not waits and (step := next((one for one in can_be_taken(request.steps) if one not in taken), None)) is not None:
        if (work := this_work()) is not None:
            # What was said since is a part of it for each step from here. Stopped, it goes no further.
            await work.may_go_on()
            if said := work.heard():
                request.added += said
                await get_requests_of_her().changed(request)
        taken.append(step)
        await _take(request, step)
        waits = step.stands == WAITS
    parts, ways = as_parts(request.steps), list(dict.fromkeys(step.way for step in taken if step.way))
    # Trying again could do something only where a step was turned to a part of her that did not do it.
    again = not waits and any(step.tried and not step.says for step in can_be_taken(request.steps))
    made = "\n\n".join(step.says for step in request.steps if step.stands == DONE)
    # What came back can hold somebody's words, so it is kept with the request. What a try came to is logged.
    return CameTo(how=f"{TURNED_TO}{', then '.join(ways)}" if ways else "she turned to nothing", again=again, parts=parts,
                  came_to="; ".join(dict.fromkeys(part.shown_by for part in parts if part.stands != "met")),
                  made={"what came back": made[:SAYS]}, private=True)
