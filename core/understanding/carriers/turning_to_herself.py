"""What she said she would do, where it is none of the kinds of work she has a way of carrying out.

Her reply is read for what it undertakes (core/understanding/what_she_says_she_does.py), and what it undertakes is begun.
Until 29 November 2026 that was so of four kinds: a program, a change to one, things found, a document read. Anything
else she said she would do was read, logged as "not hers to begin from here", and dropped. Bryan: "IF Aura says 'I'm
going to look into that' ... autonomously come back and follow up without being prompted. And I mean to build that not
as a specific 'talk, research, and come back' module. I mean granting Aura the GENERAL autonomy and capability".

So it is carried out by whatever in her addresses it. Which of her skills and her ways of thinking that is, her whole
mind decides (core/cognition/invoking_herself.py). One is turned to in a try. Where nothing comes back done, the next
try leaves out what has been tried, and what each came to is learned from. It is a request of hers like any other: kept
across a restart, gone on with after one, and what it comes to is told in the conversation.

What she turns to is given words of somebody's. Where they are the owner's own, with nothing given with them and
nothing added since, Bryan's standing yes is for it, and she may use his screen and reach outside the Mac (29 November
2026). Anybody else's words may hold anybody's, and for them she may do no more than a turn may when a file was asked
for. What would go beyond either is refused, and her Will and her permissions still decide on what is left. Her log and
her stream are told only that there was something she had said she would do.
"""
from __future__ import annotations

import logging
from typing import Any

from core.understanding.carrying_out import CameTo, Tell
from core.understanding.requests_of_her import Part, Request

logger = logging.getLogger("Aura.Understanding.HerWord")

__all__ = ["do_what_she_said"]

#: What she is doing, as the rest of her mind knows it.
TASK = "what she said she would do"
#: How long one part of her may take at it, in seconds. Nobody waits on it, and it gives way to whoever speaks.
HAS_S = 600.0
#: The most a skill may do at it (core/skills/action_scope.py): write what she makes, and nothing on somebody's
#: desktop, outside the machine or beyond her own.
NO_MORE_THAN = "read_write_artifacts"
#: The most one may do at it with Bryan's yes: his screen, and what is outside the Mac. Its grant holds it to less.
NO_MORE_WITH_HIS_YES = "external_io"
#: How a try is named by what she turned to, so that the next one leaves it out.
TURNED_TO = "she turned to "


def _came_back(found: Any) -> tuple[bool, str]:
    """Whether what she turned to came back done, by its own word for it, and what it says."""
    from core.brain.inference_gate import _what_a_tool_returned
    from core.brain.llm.her_steps import came_back_done

    says = _what_a_tool_returned(found)
    return came_back_done(found) and bool(says), says


async def do_what_she_said(request: Request, tell: Tell) -> CameTo:
    """One part of her turned to for what she said she would do, and whether it came back done."""
    from core.cognition.invoking_herself import Concern, came_of, invoked
    from core.understanding.her_model_between_turns import nobody_waiting

    tried = frozenset(one.how.removeprefix(TURNED_TO) for one in request.tries if one.how.startswith(TURNED_TO))
    # Words added since can be somebody else's.
    with_his_yes = request.his and not request.added
    concern = Concern(what=f"They said: {request.whole}\nShe said: {request.told}", kind="something she said she would do",
                      task=TASK, has_s=HAS_S, private=True, with_his_yes=with_his_yes,
                      no_more_than=NO_MORE_WITH_HIS_YES if with_his_yes else NO_MORE_THAN)
    await nobody_waiting()
    turned = await invoked(concern, leaving_out=tried)
    if turned is None:
        return CameTo(how="she turned to nothing", again=False, came_to="nothing in her addresses it",
                      parts=[Part(TASK, "unmet", "she has nothing that does it" if not tried else "nothing else in her does it")])
    done, says = _came_back(turned.found)
    came_of(turned, done)
    logger.info("Request %s: she turned to %s, and it %s.", request.id, turned.way, "came back done" if done else "did not come back done")
    # What came back can hold somebody's words, so it is kept with the request. What a try came to is logged.
    return CameTo(how=f"{TURNED_TO}{turned.way}", made={"what came back": says[:1600]},
                  parts=[Part(TASK, "met" if done else "unmet", f"{turned.way} {'came back done' if done else 'did not come back done'}")])
