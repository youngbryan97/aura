"""What she said she would do, or set herself, in the steps it takes: what each is, what each goes on from, and how each
stands.

A promise was one part of her turned to, and where that came back done, all of it was. "I'll look up the tides and remind
you" was done once the tides had been looked up. A review of her code by ChatGPT that Bryan passed on (29 November 2026,
point 5) said that she used one way at a time.

Her model says only what the steps are, and which go on from which, in a form. Anything in it that does not hold
together, and the whole of it is let go: she then has one step, all of what she said. Which part of her takes each step
is decided by her whole mind, as it is for anything she turns to.

- A step is taken once each it goes on from has been done. Where one is not done, what goes on from it is not begun,
  and what does not go on from it is.
- A step that is done is not taken again, after a restart or in another try.
- A step whose act could reach outside the Mac, or use the screen, is never taken again once that act has been begun and
  it is not known how it ended. It may have been done. Until 30 November 2026 one that was cut off was done again.
- How a step stands is kept before an act of it is begun, so none of this turns on her being closed at a good moment.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence

from pydantic import BaseModel, Field

from core.understanding.requests_of_her import HERSELF, Part, Request, Step

logger = logging.getLogger("Aura.Understanding.StepsOfAPromise")

__all__ = ["BEGUN", "DONE", "MAY_BE_DONE", "OPEN", "WAITS", "as_parts", "can_be_taken", "pick_up_from", "steps_of", "the_steps_in"]

#: How a step stands: not taken, with an act of it begun, waiting for Bryan's word, done, or begun and not known to have
#: ended.
OPEN, BEGUN, WAITS, DONE, MAY_BE_DONE = "open", "begun", "waits", "done", "may be done"
#: What a promise with one step is told as.
ALL_OF_IT = "what she said she would do"
#: How long what it is put into may be, in tokens. It holds the steps to as many as can be said in it.
_FORM_TOKENS = 1200


class _AStep(BaseModel):
    do: str = Field(description="What is done in this step, said whole: what it is done to, and with what.")
    goes_on_from: list[int] = Field(default_factory=list, description="The numbers of the steps before it whose results it "
                                    "needs, where the first step is 1. Empty where it needs none.")


class _Steps(BaseModel):
    steps: list[_AStep] = Field(default_factory=list, description="Each thing she is to do, in an order it can be done in, each "
                                "what one tool or one way of thinking can do. One step where one can do all of it.")


def the_steps_in(read: _Steps | None) -> list[Step]:
    """The steps in what was read, where there are several and all of it holds together; [] where not."""
    said = [(" ".join(one.do.split()), one.goes_on_from) for one in (read.steps if read is not None else [])]
    names = [do.casefold() for do, _from in said]
    if len(said) < 2 or not all(names) or len(set(names)) < len(names):
        return []
    if any(not 1 <= before <= at for at, (_do, goes_on_from) in enumerate(said) for before in goes_on_from):
        # One that goes on from itself, from a later one, or from one there is not, cannot be put in order.
        logger.info("the steps of a promise were not in an order they could be taken in, so it is one step")
        return []
    return [Step(do, sorted({before - 1 for before in goes_on_from})) for do, goes_on_from in said]


async def steps_of(request: Request) -> list[Step]:
    """The steps of what she said she would do: several where it takes several, and otherwise one, which is all of it."""
    from core.rebuilding.her_model import HerModelIsAwayError
    from core.understanding.her_model_between_turns import ask

    # Begun before its steps were kept: what was turned to for it is what is left out.
    tried = [one.how.removeprefix("she turned to ") for one in request.tries if one.how.startswith("she turned to ")]
    if not tried:
        try:
            # Of her own, it is what she set herself, and nobody said it.
            said = (f"What she set herself: {request.whole}\nWhat it takes:" if request.conversation == HERSELF
                    else f"They said: {request.whole}\nShe said: {request.told}\nWhat she undertook to do:")
            several = the_steps_in(await ask(said, _Steps, _FORM_TOKENS))
        except HerModelIsAwayError:
            raise  # it is waited for, as any ask of hers is
        except (OSError, RuntimeError, TypeError, ValueError) as why:
            logger.info("what the steps of a promise are was not read, so it is one step: %s", type(why).__name__)
            several = []
        if several:
            logger.info("Request %s is taken in %d steps.", request.id, len(several))
            return several
    return [Step("", tried=tried)]


def pick_up_from(steps: Sequence[Step], *, waiting: bool) -> None:
    """Settle how each step stands where nothing is being done for it now. One that was begun and could reach further than
    her own files may have been done; any other is open. So may one whose act is no longer waiting for Bryan's word
    (``waiting``), where nothing has said what came of it."""
    for step in steps:
        if step.stands == BEGUN:
            step.stands = MAY_BE_DONE if step.reaches else OPEN
        elif step.stands == WAITS and not waiting:
            step.stands = MAY_BE_DONE


def can_be_taken(steps: Sequence[Step]) -> list[Step]:
    """The steps that are open, with each they go on from done."""
    return [step for step in steps if step.stands == OPEN and all(steps[before].stands == DONE for before in step.goes_on_from)]


def as_parts(steps: Sequence[Step]) -> list[Part]:
    """Each step as a part of the request: only what is done is met."""
    parts = []
    for step in steps:
        what = step.do or ALL_OF_IT
        if step.stands == DONE:
            parts.append(Part(what, "met", f"{step.way} came back done"))
        elif step.stands == MAY_BE_DONE:
            parts.append(Part(what, "unknown", "it was begun and it is not known how it ended, so it may have been done and is "
                                               "not done again"))
        elif step.stands == WAITS:
            parts.append(Part(what, "unmet", step.says))
        elif [before for before in step.goes_on_from if steps[before].stands != DONE]:
            parts.append(Part(what, "unmet", "what it goes on from is not done"))
        else:
            parts.append(Part(what, "unmet", f"{step.tried[-1]} did not come back done" if step.tried and not step.says
                              else step.says or "it has not been begun"))
    return parts
